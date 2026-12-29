import math
from math import sin, cos, acos, degrees, floor, ceil
from typing import Optional

import numpy as np
import cv2
from skimage import transform as trans
import torch
import torch.nn.functional as F

import torchvision
from torchvision.transforms import v2

import kornia.geometry.transform as kgm

torchvision.disable_beta_transforms_warning()


def warp_affine_cpu_matrix(
    src: torch.Tensor,
    matrix_2x3: np.ndarray,
    dsize: tuple[int, int],
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    """``kornia.warp_affine`` for one BCHW float image and a NumPy 2x3 matrix.

    Kornia builds and inverts the normalized matrix on the GPU and validates it
    with a couple of dozen blocking read-backs per call. Here that 3x3 math is
    done on the CPU and the GPU only samples the image.
    """
    src_h, src_w = src.shape[-2:]
    dst_h, dst_w = dsize

    def _norm(height: int, width: int) -> np.ndarray:
        width_denom = 1e-14 if width == 1 else width - 1.0
        height_denom = 1e-14 if height == 1 else height - 1.0
        return np.array(
            [
                [2.0 / width_denom, 0.0, -1.0],
                [0.0, 2.0 / height_denom, -1.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    m3 = np.eye(3, dtype=np.float64)
    m3[0:2, :] = np.asarray(matrix_2x3, dtype=np.float64)[0:2, :]
    dst_norm_from_src_norm = (
        _norm(dst_h, dst_w) @ m3 @ np.linalg.inv(_norm(src_h, src_w))
    )
    theta = np.linalg.inv(dst_norm_from_src_norm)[0:2, :]
    theta_t = torch.from_numpy(np.ascontiguousarray(theta)).to(
        device=src.device, dtype=src.dtype
    )
    grid = F.affine_grid(
        theta_t.unsqueeze(0),
        [src.shape[0], src.shape[1], dst_h, dst_w],
        align_corners=align_corners,
    )
    return F.grid_sample(
        src, grid, align_corners=align_corners, mode=mode, padding_mode=padding_mode
    )


def affine_paste_roi(
    images: list[torch.Tensor],
    modes: list[str],
    angle: float,
    translate: tuple[float, float],
    scale: float,
    canvas_hw: tuple[int, int],
    roi: tuple[int, int, int, int],
) -> Optional[list[torch.Tensor]]:
    """Affine-warp CHW float patches straight into a region of a larger canvas.

    Same result as zero-padding each patch to ``canvas_hw``, calling
    ``v2.functional.affine(..., shear=0, center=(0, 0))`` and cropping
    ``[top:bottom, left:right]``, but only the pixels of the region are computed
    (and the sampling points are computed in float64, so they are exact).
    ``modes`` are ``"bilinear"`` or ``"nearest"``. Returns ``None`` when the
    inputs do not fit this fast path, so the caller can use the full warp.
    """
    top, bottom, left, right = roi
    canvas_h, canvas_w = canvas_hw
    if bottom <= top or right <= left or not images:
        return None
    first = images[0]
    src_h, src_w = first.shape[-2:]
    for image, mode in zip(images, modes):
        if (
            image.dim() != 3
            or not torch.is_floating_point(image)
            or image.dtype != first.dtype
            or image.device != first.device
            or image.shape[-2:] != first.shape[-2:]
            or mode not in ("bilinear", "nearest")
        ):
            return None
    if scale == 0 or top < 0 or left < 0 or bottom > canvas_h or right > canvas_w:
        return None

    # Inverse matrix exactly as torchvision builds it (no shear, centred coords).
    center_x, center_y = -canvas_w * 0.5, -canvas_h * 0.5
    rot = math.radians(float(angle))
    m_a, m_b, m_c, m_d = math.cos(rot), -math.sin(rot), math.sin(rot), math.cos(rot)
    tx, ty = float(translate[0]), float(translate[1])
    matrix = [m_d / scale, -m_b / scale, 0.0, -m_c / scale, m_a / scale, 0.0]
    matrix[2] += matrix[0] * (-center_x - tx) + matrix[1] * (-center_y - ty)
    matrix[5] += matrix[3] * (-center_x - tx) + matrix[4] * (-center_y - ty)
    matrix[2] += center_x
    matrix[5] += center_y

    # Sampling grid, with x/y in torchvision's centred pixel units. torchvision
    # normalizes by the canvas; the re-normalization to the patch is folded in.
    # Plain per-element arithmetic on purpose: a matmul here runs in TF32 when
    # the app enables it, which moves the sampling points by a visible amount.
    kx, ky = canvas_w / src_w, canvas_h / src_h
    half_w, half_h = 0.5 * canvas_w, 0.5 * canvas_h
    dtype, device = first.dtype, first.device
    roi_h, roi_w = bottom - top, right - left
    x_grid = torch.arange(left, right, dtype=torch.float64, device=device) - (
        (canvas_w - 1.0) * 0.5
    )
    y_grid = (
        torch.arange(top, bottom, dtype=torch.float64, device=device)
        - ((canvas_h - 1.0) * 0.5)
    ).unsqueeze(-1)
    grid = torch.empty(1, roi_h, roi_w, 2, dtype=dtype, device=device)
    grid[0, :, :, 0] = (
        x_grid * (matrix[0] / half_w * kx)
        + y_grid * (matrix[1] / half_w * kx)
        + ((matrix[2] / half_w + 1.0) * kx - 1.0)
    )
    grid[0, :, :, 1] = (
        x_grid * (matrix[3] / half_h * ky)
        + y_grid * (matrix[4] / half_h * ky)
        + ((matrix[5] / half_h + 1.0) * ky - 1.0)
    )

    out: list[Optional[torch.Tensor]] = [None] * len(images)
    for mode in dict.fromkeys(modes):
        idxs = [i for i, m in enumerate(modes) if m == mode]
        stacked = (
            images[idxs[0]]
            if len(idxs) == 1
            else torch.cat([images[i] for i in idxs], dim=0)
        )
        warped = F.grid_sample(
            stacked.unsqueeze(0),
            grid,
            mode=mode,
            padding_mode="zeros",
            align_corners=False,
        ).squeeze(0)
        offset = 0
        for i in idxs:
            channels = images[i].shape[0]
            out[i] = warped[offset : offset + channels]
            offset += channels
    return out  # type: ignore[return-value]


def similarity_transform_from_correspondences(src: np.ndarray, dst: np.ndarray):
    """Similarity transform from point pairs (src → dst).

    ``SimilarityTransform.from_estimate`` exists in scikit-image ≥0.21; older
    releases only provide ``estimate(src, dst)`` on an instance.
    """
    if hasattr(trans.SimilarityTransform, "from_estimate"):
        return trans.SimilarityTransform.from_estimate(src, dst)
    tform = trans.SimilarityTransform()
    tform.estimate(src, dst)
    return tform


# <--left profile
src1 = np.array(
    [
        [51.642, 50.115],
        [57.617, 49.990],
        [35.740, 69.007],
        [51.157, 89.050],
        [57.025, 89.702],
    ],
    dtype=np.float32,
)

# <--left
src2 = np.array(
    [
        [45.031, 50.118],
        [65.568, 50.872],
        [39.677, 68.111],
        [45.177, 86.190],
        [64.246, 86.758],
    ],
    dtype=np.float32,
)

# ---frontal
src3 = np.array(
    [
        [39.730, 51.138],
        [72.270, 51.138],
        [56.000, 68.493],
        [42.463, 87.010],
        [69.537, 87.010],
    ],
    dtype=np.float32,
)

# -->right
src4 = np.array(
    [
        [46.845, 50.872],
        [67.382, 50.118],
        [72.737, 68.111],
        [48.167, 86.758],
        [67.236, 86.190],
    ],
    dtype=np.float32,
)

# -->right profile
src5 = np.array(
    [
        [54.796, 49.990],
        [60.771, 50.115],
        [76.673, 69.007],
        [55.388, 89.702],
        [61.257, 89.050],
    ],
    dtype=np.float32,
)

# src1..src5 are the canonical ArcFace yaw templates (left profile → right
# profile). Hand-made pitch variants used to be appended here, but they changed the
# crop scale by ~18% when they won the search, which made the GhostFace target crop
# jump between frames on nodding heads. Only add templates that come from the
# ArcFace/InsightFace reference set.
src = np.array([src1, src2, src3, src4, src5])
src_map = {112: src, 224: src * 2}

arcface_src = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

arcface_src = np.expand_dims(arcface_src, axis=0)

# Definisci i punti di riferimento come tensore PyTorch
arcface_src_cuda = torch.tensor(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=torch.float32,
)  # Shape: (5, 2)

# F-09: module-level constant matrices for color-space conversions (avoid re-allocating per call)
_RGB_TO_YUV = torch.tensor(
    [
        [0.299, 0.587, 0.114],
        [-0.14713, -0.28886, 0.436],
        [0.615, -0.51499, -0.10001],
    ],
    dtype=torch.float32,
)

_YUV_TO_RGB = torch.tensor(
    [[1, 0, 1.13983], [1, -0.39465, -0.58060], [1, 2.03211, 0]],
    dtype=torch.float32,
)

_RGB_TO_XYZ = torch.tensor(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=torch.float32,
)

_XYZ_WHITE_D65 = torch.tensor([0.95047, 1.00000, 1.08883], dtype=torch.float32)

_XYZ_TO_RGB = torch.tensor(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=torch.float32,
)


def pad_image_by_size(img, image_size):
    # Se image_size non è una tupla, crea una tupla con altezza e larghezza uguali
    if not isinstance(image_size, tuple):
        image_size = (image_size, image_size)

    # Larghezza e altezza dell'immagine
    w, h = img.size(dim=2), img.size(dim=1)

    # Dimensioni target
    target_h, target_w = image_size

    # Verifica se la larghezza o l'altezza è inferiore alle dimensioni target
    if w < target_w or h < target_h:
        # Calcolo del padding necessario a destra e in basso
        pad_right = max(target_w - w, 0)  # Assicura che il padding sia non negativo
        pad_bottom = max(target_h - h, 0)  # Assicura che il padding sia non negativo

        # Aggiungi padding all'immagine (pad_left, pad_right, pad_top, pad_bottom)
        img = torch.nn.functional.pad(
            img, (0, pad_right, 0, pad_bottom), mode="constant", value=0
        )

    return img


def warp_affine_np(
    img: torch.Tensor,
    M: np.ndarray,
    dsize: tuple[int, int],
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    """``kornia.warp_affine`` for one matrix that lives in NumPy.

    Kornia inverts two 3x3 matrices on the GPU per call, and each one makes the CPU
    wait for the GPU. Here the sampling matrix is computed on the CPU.

    Args:
        img: (C, H, W) or (B, C, H, W) float tensor.
        M: 2x3 or 3x3 matrix from source to destination pixels.
        dsize: Output (height, width).
    """

    def to_pixels(height: int, width: int) -> np.ndarray:
        # Kornia normalizes with (size - 1) whatever align_corners says.
        sx, sy = max(width - 1, 1e-14) / 2.0, max(height - 1, 1e-14) / 2.0
        return np.array([[sx, 0.0, sx], [0.0, sy, sy], [0.0, 0.0, 1.0]])

    src = img.unsqueeze(0) if img.dim() == 3 else img
    batch, channels, height, width = src.shape
    matrix = np.eye(3)
    matrix[:2] = np.asarray(M, dtype=np.float64)[:2]
    theta = (
        np.linalg.inv(to_pixels(height, width))
        @ np.linalg.inv(matrix)
        @ to_pixels(dsize[0], dsize[1])
    )
    theta_t = torch.from_numpy(theta[:2].astype(np.float32)).to(
        src.device, dtype=src.dtype, non_blocking=True
    )
    grid = torch.nn.functional.affine_grid(
        theta_t.expand(batch, 2, 3),
        [batch, channels, dsize[0], dsize[1]],
        align_corners=align_corners,
    )
    out = torch.nn.functional.grid_sample(
        src, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners
    )
    return out.squeeze(0) if img.dim() == 3 else out


def transform(img, center, output_size, scale, rotation):
    """
    OPTIMIZED: GPU Warping using Kornia.
    """
    # pad image by image size
    img = pad_image_by_size(img, output_size)

    scale_ratio = scale
    rot = float(rotation) * np.pi / 180.0
    t1 = trans.SimilarityTransform(scale=scale_ratio)
    cx = center[0] * scale_ratio
    cy = center[1] * scale_ratio
    t2 = trans.SimilarityTransform(translation=(-1 * cx, -1 * cy))
    t3 = trans.SimilarityTransform(rotation=rot)
    t4 = trans.SimilarityTransform(translation=(output_size / 2, output_size / 2))
    t = t1 + t2 + t3 + t4
    M = t.params[0:2]

    cropped = warp_affine_np(img.float(), M, (output_size, output_size)).squeeze(0)

    return cropped.to(img.dtype), M


def trans_points2d(pts, M):
    # Add a column of ones to the pts array to create homogeneous coordinates
    ones_column = np.ones((pts.shape[0], 1), dtype=np.float32)
    homogeneous_pts = np.hstack([pts, ones_column])

    # Perform the matrix multiplication for all points at once
    transformed_pts = np.dot(homogeneous_pts, M.T)

    # Return only the first two columns (x and y coordinates)
    return transformed_pts[:, :2]


def trans_points3d(pts, M):
    scale = np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2)

    # Add a column of ones to the pts array to create homogeneous coordinates for 2D transformation
    ones_column = np.ones((pts.shape[0], 1), dtype=np.float32)
    homogeneous_pts = np.hstack([pts[:, :2], ones_column])

    # Perform the matrix multiplication for all points at once
    transformed_2d = np.dot(homogeneous_pts, M.T)

    # Scale the z-coordinate
    scaled_z = pts[:, 2] * scale

    # Combine the transformed 2D points with the scaled z-coordinate
    transformed_pts = np.hstack([transformed_2d[:, :2], scaled_z.reshape(-1, 1)])

    return transformed_pts


def trans_points(pts, M):
    if pts.shape[1] == 2:
        return trans_points2d(pts, M)
    else:
        return trans_points3d(pts, M)


def estimate_affine_matrix_3d23d(X, Y):
    """Using least-squares solution
    Args:
        X: [n, 3]. 3d points(fixed)
        Y: [n, 3]. corresponding 3d points(moving). Y = PX
    Returns:
        P_Affine: (3, 4). Affine camera matrix (the third row is [0, 0, 0, 1]).
    """
    X_homo = np.hstack((X, np.ones([X.shape[0], 1])))  # n x 4
    P = np.linalg.lstsq(X_homo, Y, rcond=None)[0].T  # Affine matrix. 3 x 4
    return P


def P2sRt(P):
    """decompositing camera matrix P
    Args:
        P: (3, 4). Affine Camera Matrix.
    Returns:
        s: scale factor.
        R: (3, 3). rotation matrix.
        t: (3,). translation.
    """
    t = P[:, 3]
    R1 = P[0:1, :3]
    R2 = P[1:2, :3]
    # F-13: guard against zero-norm division
    if np.linalg.norm(R1) < 1e-9:
        return 1.0, np.eye(3), np.zeros(3)
    s = (np.linalg.norm(R1) + np.linalg.norm(R2)) / 2.0
    r1 = R1 / np.linalg.norm(R1)
    r2 = R2 / np.linalg.norm(R2)
    r3 = np.cross(r1, r2)

    R = np.concatenate((r1, r2, r3), 0)
    return s, R, t


def matrix2angle(R):
    """get three Euler angles from Rotation Matrix
    Args:
        R: (3,3). rotation matrix
    Returns:
        x: pitch
        y: yaw
        z: roll
    """
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])

    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0

    # rx, ry, rz = np.rad2deg(x), np.rad2deg(y), np.rad2deg(z)
    rx, ry, rz = x * 180 / np.pi, y * 180 / np.pi, z * 180 / np.pi
    return rx, ry, rz


def warp_affine_torchvision(
    img,
    matrix,
    image_size,
    rotation_ratio=0.0,  # Gardé pour compatibilité des anciens appels, mais ignoré
    border_value=0.0,
    border_mode="replicate",
    interpolation_value=v2.functional.InterpolationMode.NEAREST,
    device="cpu",
):
    """
    OPTIMIZED: Bypasses slow matrix decomposition and CPU trigonometry.
    Feeds the 2x3 affine matrix directly to Kornia for instant GPU rendering.
    """
    if isinstance(image_size, int):
        image_size = (image_size, image_size)

    # Convertir en tenseur si c'est un numpy array
    if isinstance(img, torch.Tensor):
        img_tensor = img.to(device).float()
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
    else:
        img_tensor = (
            torch.from_numpy(img).unsqueeze(0).permute(0, 3, 1, 2).float().to(device)
        )

    # Charger la matrice Numpy sur le GPU
    M_tensor = torch.from_numpy(matrix).float().unsqueeze(0).to(device)

    # Mapping des paramètres vers Kornia
    mode_kgm = (
        "nearest"
        if interpolation_value == v2.functional.InterpolationMode.NEAREST
        else "bilinear"
    )
    padding_mode_kgm = "border" if border_mode == "replicate" else "zeros"

    # Warping direct sur VRAM
    warped_img_tensor = kgm.warp_affine(
        img_tensor,
        M_tensor,
        dsize=image_size,
        mode=mode_kgm,
        padding_mode=padding_mode_kgm,
        align_corners=True,
    ).squeeze(0)

    # Restauration du type d'origine
    if isinstance(img, torch.Tensor):
        warped_img_tensor = warped_img_tensor.to(img.dtype)

    return warped_img_tensor


def umeyama(src, dst, estimate_scale):
    num = src.shape[0]
    dim = src.shape[1]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    A = np.dot(dst_demean.T, src_demean) / num
    d = np.ones((dim,), dtype=np.double)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1
    T = np.eye(dim + 1, dtype=np.double)
    # F-14: guard against zero variance (degenerate point cloud)
    var_sum = src_demean.var(axis=0).sum()
    if var_sum < 1e-10:
        return np.nan * T
    U, S, V = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.nan * T
    elif rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(V) > 0:
            T[:dim, :dim] = np.dot(U, V)
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = np.dot(U, np.dot(np.diag(d), V))
            d[dim - 1] = s
    else:
        T[:dim, :dim] = np.dot(U, np.dot(np.diag(d), V.T))
    if estimate_scale:
        scale = 1.0 / src_demean.var(axis=0).sum() * np.dot(S, d)
    else:
        scale = 1.0
    T[:dim, dim] = dst_mean - scale * np.dot(T[:dim, :dim], src_mean.T)
    T[:dim, :dim] *= scale
    return T


def get_matrix(lmk, templates):
    if templates.shape[0] == 1:
        return umeyama(lmk, templates[0], True)[0:2, :]
    test_lmk = np.insert(lmk, 2, values=np.ones(5), axis=1)
    min_error, best_matrix = float("inf"), []
    for i in np.arange(templates.shape[0]):
        matrix = umeyama(lmk, templates[i], True)[0:2, :]
        error = np.sum(
            np.sqrt(np.sum((np.dot(matrix, test_lmk.T).T - templates[i]) ** 2, axis=1))
        )
        if error < min_error:
            min_error, best_matrix = error, matrix
    return best_matrix


def align_crop(
    img, lmk, image_size, mode="arcfacemap", interpolation=v2.InterpolationMode.NEAREST
):
    templates = get_arcface_template(image_size=image_size, mode=mode)

    matrix = get_matrix(lmk, templates)
    #'''
    # warped = cv2.warpAffine(
    #    img,
    #    matrix,
    #    (image_size, image_size),
    #    borderValue=0.0,
    #    borderMode=cv2.BORDER_REPLICATE,
    # )
    #'''
    warped = warp_affine_torchvision(
        img,
        matrix,
        (image_size, image_size),
        rotation_ratio=57.2958,
        border_value=0.0,
        border_mode="replicate",
        interpolation_value=v2.functional.InterpolationMode.NEAREST,
        device=img.device,
    )

    return warped, matrix


# FaceFusion warp template ``mtcnn_512`` (ReHiFace-S / hififace_unofficial_256), normalized × crop size
MTCNN_512_TEMPLATE = np.array(
    [
        [0.36562865, 0.46733799],
        [0.63305391, 0.46585885],
        [0.50019127, 0.61942959],
        [0.39032951, 0.77598822],
        [0.61178945, 0.77476328],
    ],
    dtype=np.float32,
)


def get_mtcnn_512_template(image_size: int) -> np.ndarray:
    """5-point template in pixel coords for a square crop of ``image_size`` (FaceFusion HiFiFace)."""
    s = np.array([float(image_size), float(image_size)], dtype=np.float32)
    return MTCNN_512_TEMPLATE * s


def get_arcface_template(image_size=112, mode="arcface112"):
    """Canonical 5-point template(s) for a square crop, shaped ``(N, 5, 2)``."""
    if mode == "arcface112":
        template = float(image_size) / 112.0 * arcface_src
    elif mode == "arcface128":
        factor = float(image_size) / 128.0
        template = arcface_src * factor
        # arcface_src is (1, 5, 2): shift the x coordinate of every point, not
        # both coordinates of the first one (left eye).
        template[:, :, 0] += factor * 8.0
    elif mode == "inswapper128":
        # Centred crop at 0.8877x of arcface128 (vertical centre 73.5/128): the
        # framing Inswapper/InStyle/DFM have always used here, without the
        # off-centre skew the old arcface128 indexing bug added. Keeps the chin
        # inside the default border mask.
        factor = float(image_size) / 128.0
        mean = arcface_src.mean(axis=1, keepdims=True)
        center = np.array([[[64.0, 73.5]]], dtype=np.float32)
        template = ((arcface_src - mean) * np.float32(0.8877) + center) * factor
    else:
        template = float(image_size) / 112.0 * src_map[112]

    return template


class FaceAlignmentError(ValueError):
    """The detected landmarks could not be aligned to a face template."""


def estimate_face_similarity(lmk, template):
    """Similarity transform ``lmk`` -> ``template``, or ``None`` if degenerate.

    Same least-squares fit as ``SimilarityTransform.from_estimate``. For five 2D
    points it has a closed form, more than ten times faster than the general SVD.
    This runs several times per face and holds the GIL, so it slows every thread.
    """
    lmk = np.asarray(lmk, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)
    if lmk.shape != (5, 2) or template.shape != (5, 2):
        return None
    # Plain floats: NumPy calls cost more than the arithmetic on five points.
    src = lmk.tolist()
    dst = template.tolist()
    src_x = sum(x for x, _ in src) / 5.0
    src_y = sum(y for _, y in src) / 5.0
    dst_x = sum(x for x, _ in dst) / 5.0
    dst_y = sum(y for _, y in dst) / 5.0
    dot = cross = spread = 0.0
    for (x, y), (u, v) in zip(src, dst):
        x -= src_x
        y -= src_y
        u -= dst_x
        v -= dst_y
        dot += x * u + y * v
        cross += x * v - y * u
        spread += x * x + y * y
    # The relative limit rejects coincident points that differ only by rounding.
    if (
        not math.isfinite(spread)
        or spread <= 1e-12 * (src_x * src_x + src_y * src_y)
        or not math.isfinite(dot + cross)
        or (dot == 0.0 and cross == 0.0)
    ):
        return None
    a = dot / spread
    b = cross / spread
    return trans.SimilarityTransform(
        matrix=np.array(
            [
                [a, -b, dst_x - a * src_x + b * src_y],
                [b, a, dst_y - b * src_x - a * src_y],
                [0.0, 0.0, 1.0],
            ]
        )
    )


# lmk is prediction; src is template
def estimate_norm_arcface_template(lmk, src=arcface_src):
    """Best matching template. Raises ``FaceAlignmentError`` on degenerate landmarks."""
    if np.shape(lmk) != (5, 2) or not np.isfinite(lmk).all():
        raise FaceAlignmentError("Expected five finite face landmarks")
    lmk_tran = np.insert(lmk, 2, values=np.ones(5), axis=1)
    min_M = None
    min_index = 0
    min_error = float("inf")

    for i in np.arange(src.shape[0]):
        tform = estimate_face_similarity(lmk, src[i])
        if tform is None:
            continue
        M = tform.params[0:2, :]

        # results is (2, 5), we need it to be (5, 2) to match src[i]
        results = np.dot(M, lmk_tran.T)
        results = results.T

        error = np.sum(np.sqrt(np.sum((results - src[i]) ** 2, axis=1)))
        if error < min_error:
            min_error = error
            min_M = M
            min_index = i
    if min_M is None:
        raise FaceAlignmentError("Could not estimate a similarity transform")
    return min_M, min_index


# Source-side ramps only depend on the crop size and device, so keep them.
_FEATHER_RAMP_CACHE: dict[tuple, torch.Tensor] = {}


@torch.no_grad()
def build_feathered_warp_valid_mask(
    src_h: int,
    src_w: int,
    m_inv: torch.Tensor,
    dsize: tuple[int, int],
    *,
    inset: int = 2,
    feather: int = 8,
) -> torch.Tensor:
    """Build a [1, H_dst, W_dst] inverse-warped validity mask with an inward smoothstep ramp.

    Keeps the outer ``inset`` pixels and everything outside the source boundary at
    exact 0.0 (no border-replicated pixel bleed), ramps smoothly 0 -> 1 inward over
    ``feather`` pixels, and stays 1.0 in the interior. Ported from upstream #403.
    """
    device = m_inv.device
    min_dim = min(int(src_h), int(src_w))
    safe_inset = min(int(inset), max(0, (min_dim - 2) // 4))
    safe_feather = min(int(feather), max(1, (min_dim - 2 * safe_inset) // 4))

    key = (int(src_h), int(src_w), safe_inset, safe_feather, str(device))
    src_mask = _FEATHER_RAMP_CACHE.get(key)
    if src_mask is None:
        y_idx = torch.arange(src_h, device=device, dtype=torch.float32)
        x_idx = torch.arange(src_w, device=device, dtype=torch.float32)
        dist_y = torch.minimum(y_idx, float(src_h - 1) - y_idx)
        dist_x = torch.minimum(x_idx, float(src_w - 1) - x_idx)
        ty = ((dist_y - float(safe_inset)) / float(safe_feather)).clamp(0.0, 1.0)
        tx = ((dist_x - float(safe_inset)) / float(safe_feather)).clamp(0.0, 1.0)
        ry = ty * ty * (3.0 - 2.0 * ty)
        rx = tx * tx * (3.0 - 2.0 * tx)
        src_mask = (ry.unsqueeze(1) * rx.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
        _FEATHER_RAMP_CACHE[key] = src_mask

    valid_mask = kgm.warp_affine(
        src_mask,
        m_inv.float(),
        dsize=(int(dsize[0]), int(dsize[1])),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return valid_mask.squeeze(0).clamp_(0.0, 1.0)


# lmk is prediction; src is template
def estimate_norm(lmk, image_size=112, mode="arcface112"):
    return estimate_norm_arcface_template(
        lmk, src=get_arcface_template(image_size=image_size, mode=mode)
    )


def warp_face_by_bounding_box(img, bboxes, image_size=112):
    """
    OPTIMIZED: GPU Warping using Kornia.
    """
    # pad image by image size
    img = pad_image_by_size(img, image_size)

    source_points = np.array(
        [
            [bboxes[0], bboxes[1]],
            [bboxes[2], bboxes[1]],
            [bboxes[0], bboxes[3]],
            [bboxes[2], bboxes[3]],
        ]
    ).astype(np.float32)

    target_points = np.array(
        [[0, 0], [image_size, 0], [0, image_size], [image_size, image_size]]
    ).astype(np.float32)

    tform = similarity_transform_from_correspondences(source_points, target_points)
    M = tform.params[0:2]

    M_tensor = torch.from_numpy(M).float().unsqueeze(0).to(img.device)
    img_b = img.unsqueeze(0) if img.dim() == 3 else img

    img_warped = kgm.warp_affine(
        img_b.float(),
        M_tensor,
        dsize=(image_size, image_size),
        mode="bilinear",
        align_corners=True,
    ).squeeze(0)

    return img_warped.to(img.dtype), M


def warp_face_by_face_landmark_5(
    img,
    kpss,
    image_size=112,
    mode="arcface112",
    interpolation=v2.InterpolationMode.NEAREST,
):
    """
    OPTIMIZED: GPU Warping using Kornia.
    """
    # pad image by image size
    img = pad_image_by_size(img, image_size)

    M, pose_index = estimate_norm(kpss, image_size, mode=mode)

    img_b = img.unsqueeze(0) if img.dim() == 3 else img

    mode_kgm = (
        "nearest" if interpolation == v2.InterpolationMode.NEAREST else "bilinear"
    )

    if img_b.shape[0] == 1:
        img_warped = warp_affine_cpu_matrix(
            img_b.float(),
            M,
            dsize=(image_size, image_size),
            mode=mode_kgm,
            align_corners=True,
        ).squeeze(0)
    else:
        M_tensor = torch.from_numpy(M).float().unsqueeze(0).to(img.device)
        img_warped = kgm.warp_affine(
            img_b.float(),
            M_tensor,
            dsize=(image_size, image_size),
            mode=mode_kgm,
            align_corners=True,
        ).squeeze(0)

    return img_warped.to(img.dtype), M


def getRotationMatrix2D(center, output_size, scale, rotation, is_clockwise=True):
    scale_ratio = scale
    if not is_clockwise:
        rotation = -rotation
    rot = float(rotation) * np.pi / 180.0
    t1 = trans.SimilarityTransform(scale=scale_ratio)
    cx = center[0] * scale_ratio
    cy = center[1] * scale_ratio
    t2 = trans.SimilarityTransform(translation=(-1 * cx, -1 * cy))
    t3 = trans.SimilarityTransform(rotation=rot)
    t4 = trans.SimilarityTransform(translation=(output_size / 2, output_size / 2))
    t = t1 + t2 + t3 + t4
    M = t.params[0:2]

    return M


def invertAffineTransform(M):
    """
    t = trans.SimilarityTransform()
    t.params[0:2] = M
    IM = t.inverse.params[0:2, :]

    Returns a 2x3 affine matrix (the inverse), not the full 3x3 homogeneous form.
    All callers should receive and use a 2x3 matrix.
    """
    M_H = np.vstack([M, np.array([0, 0, 1])])
    IM = np.linalg.inv(M_H)

    # F-02: return only the 2x3 affine rows, not the full 3x3 homogeneous matrix
    return IM[0:2, :]


def warp_face_by_bounding_box_for_landmark_68(img, bbox, input_size):
    """
    OPTIMIZED: GPU Warping using Kornia.
    """
    # pad image by image size
    img = pad_image_by_size(img, input_size[0])

    scale = 195 / np.subtract(bbox[2:], bbox[:2]).max()
    translation = (256 - np.add(bbox[2:], bbox[:2]) * scale) * 0.5
    affine_matrix = np.array([[scale, 0, translation[0]], [0, scale, translation[1]]])

    M_tensor = torch.from_numpy(affine_matrix).float().unsqueeze(0).to(img.device)
    img_b = img.unsqueeze(0) if img.dim() == 3 else img

    crop_image = (
        kgm.warp_affine(
            img_b.float(),
            M_tensor,
            dsize=(input_size[1], input_size[0]),
            mode="bilinear",
            align_corners=True,
        )
        .squeeze(0)
        .to(img.dtype)
    )

    # Post-processing (CLAHE on CPU if too dark, kept as original as it's a rare fallback)
    if torch.mean(crop_image.to(dtype=torch.float32)[0, :, :]) < 30:
        lab = cv2.cvtColor(
            crop_image.permute(1, 2, 0).to("cpu").numpy(), cv2.COLOR_RGB2Lab
        )
        # F-06: CLAHE requires uint8; convert L channel from float Lab range to uint8 and back
        clahe = cv2.createCLAHE(clipLimit=2)
        L_u8 = (lab[:, :, 0] * 2.55).clip(0, 255).astype(np.uint8)
        L_eq = clahe.apply(L_u8)
        lab[:, :, 0] = L_eq.astype(np.float32) / 2.55
        crop_image = (
            torch.from_numpy(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB))
            .to(img.device)
            .permute(2, 0, 1)
        )

    return crop_image, affine_matrix


def warp_face_by_bounding_box_for_landmark_98(img, bbox_org, input_size):
    """
    :param img: raw image
    :param bbox: the bbox for the face
    :param input_size: tuple input image size
    :return:
    """
    # pad image by image size
    img = pad_image_by_size(img, input_size[0])

    ##preprocess
    bbox = bbox_org.copy()
    min_face = 20
    base_extend_range = [0.2, 0.3]
    bbox_width = bbox[2] - bbox[0]
    bbox_height = bbox[3] - bbox[1]
    if bbox_width <= min_face or bbox_height <= min_face:
        return None, None
    add = int(max(bbox_width, bbox_height))

    bimg = torch.nn.functional.pad(img, (add, add, add, add), "constant", 0)

    bbox += add

    face_width = (1 + 2 * base_extend_range[0]) * bbox_width
    center = [(bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2]

    ### make the box as square
    bbox[0] = center[0] - face_width // 2
    bbox[1] = center[1] - face_width // 2
    bbox[2] = center[0] + face_width // 2
    bbox[3] = center[1] + face_width // 2

    # crop
    bbox = bbox.astype(np.int32)
    crop_image = bimg[:, bbox[1] : bbox[3], bbox[0] : bbox[2]]

    h, w = (crop_image.size(dim=1), crop_image.size(dim=2))

    t_resize = v2.Resize((input_size[1], input_size[0]), antialias=False)
    crop_image = t_resize(crop_image)

    return crop_image, [h, w, bbox[1], bbox[0], add]


def create_bounding_box_from_face_landmark_106_98_68(face_landmark_106_98_68):
    min_x, min_y = np.min(face_landmark_106_98_68, axis=0)
    max_x, max_y = np.max(face_landmark_106_98_68, axis=0)
    # F-16: use int32 to avoid overflow for coordinates > 32767
    bounding_box = np.array([min_x, min_y, max_x, max_y]).astype(np.int32)
    return bounding_box


def convert_face_landmark_68_to_5(face_landmark_68, face_landmark_68_score):
    lm_idx = np.array([31, 37, 40, 43, 46, 49, 55], dtype=np.int32) - 1
    face_landmark_5 = np.stack(
        [
            np.mean(face_landmark_68[lm_idx[[1, 2]], :], 0),  # left eye
            np.mean(face_landmark_68[lm_idx[[3, 4]], :], 0),  # right eye
            face_landmark_68[lm_idx[0], :],  # nose
            face_landmark_68[lm_idx[5], :],  # lip
            face_landmark_68[lm_idx[6], :],  # lip
        ],
        axis=0,
    )

    if np.any(face_landmark_68_score):
        face_landmark_5_score = np.stack(
            [
                np.mean(face_landmark_68_score[lm_idx[[1, 2]], :], 0),  # left eye
                np.mean(face_landmark_68_score[lm_idx[[3, 4]], :], 0),  # right eye
                face_landmark_68_score[lm_idx[0], :],  # nose
                face_landmark_68_score[lm_idx[5], :],  # lip
                face_landmark_68_score[lm_idx[6], :],  # lip
            ],
            axis=0,
        )
    else:
        face_landmark_5_score = np.array([])

    return face_landmark_5, face_landmark_5_score


def convert_face_landmark_98_to_5(face_landmark_98, face_landmark_98_score):
    face_landmark_5 = np.array(
        [
            face_landmark_98[96],  # eye left
            face_landmark_98[97],  # eye-right
            face_landmark_98[54],  # nose,
            face_landmark_98[76],  # lip left
            face_landmark_98[82],  # lip right
        ]
    )

    face_landmark_5_score = np.array(
        [
            face_landmark_98_score[96],  # eye left
            face_landmark_98_score[97],  # eye-right
            face_landmark_98_score[54],  # nose,
            face_landmark_98_score[76],  # lip left
            face_landmark_98_score[82],  # lip right
        ]
    )

    return face_landmark_5, face_landmark_5_score


# TUFA's dense 314-point set. It is not a dataset topology, so these indices were
# recovered from the export fork's structure prompts: TUFA addresses a landmark by its
# anchor position in a canonical mean face, so an anchor that Prompt/shape_314.npz
# shares with Prompt/shape_98.npz is the same semantic point. The five below are exact
# (0.0000 px) anchor matches for WFLW 96/97/54/76/82, and running both graphs on the
# same crop puts the predicted pairs within 0.15 px of each other on the CPU EP and
# 0.05 px through the app's TensorRT path (a wrong pairing is ~87 px off, for scale).
LANDMARK_314_EYE_LEFT = 312
LANDMARK_314_EYE_RIGHT = 313
LANDMARK_314_NOSE_TIP = 154
LANDMARK_314_LIP_LEFT = 51
LANDMARK_314_LIP_RIGHT = 258
# Eye corners, used only for the use_mean_eyes variant. WFLW's lid points (62/66,
# 70/74) have no exact counterpart in the 314 set, so this averages the two corners
# per eye instead of four points; on the canonical face that lands within a pixel of
# the four-point mean.
LANDMARK_314_EYE_LEFT_CORNERS = [28, 126]  # WFLW 60 (outer), 64 (inner)
LANDMARK_314_EYE_RIGHT_CORNERS = [186, 283]  # WFLW 68 (inner), 72 (outer)


def convert_face_landmark_314_to_5(face_landmark_314, face_landmark_314_score):
    face_landmark_5 = np.array(
        [
            face_landmark_314[LANDMARK_314_EYE_LEFT],  # eye left
            face_landmark_314[LANDMARK_314_EYE_RIGHT],  # eye-right
            face_landmark_314[LANDMARK_314_NOSE_TIP],  # nose,
            face_landmark_314[LANDMARK_314_LIP_LEFT],  # lip left
            face_landmark_314[LANDMARK_314_LIP_RIGHT],  # lip right
        ]
    )

    face_landmark_5_score = np.array(
        [
            face_landmark_314_score[LANDMARK_314_EYE_LEFT],  # eye left
            face_landmark_314_score[LANDMARK_314_EYE_RIGHT],  # eye-right
            face_landmark_314_score[LANDMARK_314_NOSE_TIP],  # nose,
            face_landmark_314_score[LANDMARK_314_LIP_LEFT],  # lip left
            face_landmark_314_score[LANDMARK_314_LIP_RIGHT],  # lip right
        ]
    )

    return face_landmark_5, face_landmark_5_score


def convert_face_landmark_106_to_5(face_landmark_106):
    face_landmark_5 = np.array(
        [
            face_landmark_106[38],  # eye left
            face_landmark_106[88],  # eye-right
            face_landmark_106[86],  # nose,
            face_landmark_106[52],  # lip left
            face_landmark_106[61],  # lip right
        ]
    )

    return face_landmark_5


def convert_face_landmark_203_to_5(face_landmark_203, use_mean_eyes=False):
    if use_mean_eyes:
        eye_left = np.mean(
            face_landmark_203[[0, 6, 12, 18]], axis=0
        )  # Average of left eye points
        eye_right = np.mean(
            face_landmark_203[[24, 30, 36, 42]], axis=0
        )  # Average of right eye points
    else:
        eye_left = face_landmark_203[197]  # Specific left eye point
        eye_right = face_landmark_203[198]  # Specific right eye point

    nose = face_landmark_203[201]  # Nose
    lip_left = face_landmark_203[48]  # Left lip corner
    lip_right = face_landmark_203[66]  # Right lip corner

    face_landmark_5 = np.array([eye_left, eye_right, nose, lip_left, lip_right])

    return face_landmark_5


def convert_face_landmark_478_to_5(face_landmark_478, use_mean_eyes=False):
    if use_mean_eyes:
        eye_left = np.mean(
            face_landmark_478[[472, 471, 470, 469]], axis=0
        )  # Average of left eye points
        eye_right = np.mean(
            face_landmark_478[[477, 476, 475, 474]], axis=0
        )  # Average of right eye points
    else:
        eye_left = face_landmark_478[468]  # Specific left eye point
        eye_right = face_landmark_478[473]  # Specific right eye point

    nose = face_landmark_478[4]  # Nose
    lip_left = face_landmark_478[61]  # Left lip corner
    lip_right = face_landmark_478[291]  # Right lip corner

    face_landmark_5 = np.array([eye_left, eye_right, nose, lip_left, lip_right])

    return face_landmark_5


def convert_face_landmark_x_to_5(pts, **kwargs):
    pts_score = kwargs.get("pts_score", [])
    use_mean_eyes = kwargs.get("use_mean_eyes", False)

    if pts.shape[0] == 5:
        return pts
    elif pts.shape[0] == 68:
        pt5 = convert_face_landmark_68_to_5(
            face_landmark_68=pts, face_landmark_68_score=pts_score
        )
    elif pts.shape[0] == 98:
        pt5 = convert_face_landmark_98_to_5(
            face_landmark_98=pts, face_landmark_98_score=pts_score
        )
    elif pts.shape[0] == 314:
        pt5 = convert_face_landmark_314_to_5(
            face_landmark_314=pts, face_landmark_314_score=pts_score
        )
    elif pts.shape[0] == 106:
        pt5 = convert_face_landmark_106_to_5(face_landmark_106=pts)
    elif pts.shape[0] == 203:
        pt5 = convert_face_landmark_203_to_5(
            face_landmark_203=pts, use_mean_eyes=use_mean_eyes
        )
    elif pts.shape[0] == 478:
        pt5 = convert_face_landmark_478_to_5(
            face_landmark_478=pts, use_mean_eyes=use_mean_eyes
        )
    else:
        raise ValueError(f"Unknow shape: {pts.shape}")

    return pt5


def test_bbox_landmarks(img, bbox, kpss, caption="image", show_kpss_label=False):
    image = img.permute(1, 2, 0).to("cpu").numpy().copy()
    if len(bbox) > 0:
        box = bbox.astype(int)
        color = (255, 0, 0)
        cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), color, 2)

    if len(kpss) > 0:
        for i in range(kpss.shape[0]):
            kps = kpss[i].astype(int)
            color = (0, 0, 255)
            cv2.circle(image, (kps[0], kps[1]), 1, color, 2)
            text = None
            if show_kpss_label:
                if kpss.shape[0] == 5:
                    match i:
                        case 0:
                            text = "LE"
                        case 1:
                            text = "RE"
                        case 2:
                            text = "NO"
                        case 3:
                            text = "LM"
                        case 4:
                            text = "RM"
                else:
                    text = str(i)

                image = cv2.putText(
                    image,
                    text,
                    (kps[0], kps[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                    False,
                )

    cv2.imshow(caption, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def test_multi_bbox_landmarks(
    img, bboxes, kpss, caption="image", show_kpss_label=False
):
    if len(bboxes) > 0 and len(kpss) > 0:
        for i in range(np.array(kpss).shape[0]):
            test_bbox_landmarks(
                img,
                bboxes[i],
                kpss[i],
                caption=caption,
                show_kpss_label=show_kpss_label,
            )
    elif len(bboxes) > 0:
        for i in range(np.array(bboxes).shape[0]):
            test_bbox_landmarks(
                img, bboxes[i], [], caption=caption, show_kpss_label=show_kpss_label
            )
    elif len(kpss) > 0:
        for i in range(np.array(kpss).shape[0]):
            test_bbox_landmarks(
                img, [], kpss[i], caption=caption, show_kpss_label=show_kpss_label
            )


def detect_img_color(img):
    frame = img.permute(1, 2, 0)

    b = frame[:, :, :1]
    g = frame[:, :, 1:2]
    r = frame[:, :, 2:]

    # computing the mean
    b_mean = torch.mean(b.to(float))
    g_mean = torch.mean(g.to(float))
    r_mean = torch.mean(r.to(float))

    # displaying the most prominent color
    if b_mean > g_mean and b_mean > r_mean:
        return "BGR"
    elif g_mean > r_mean and g_mean > b_mean:
        return "GBR"

    return "RGB"


def get_face_orientation(face_size, lmk):
    """Roll angle in degrees, or ``None`` when the landmarks are degenerate."""
    if not np.isfinite(face_size) or face_size <= 0:
        return None
    tform = estimate_face_similarity(lmk, float(face_size) / 112.0 * arcface_src[0])
    return None if tform is None else np.rad2deg(tform.rotation)


def rgb_to_yuv(image, normalize=False):
    """
    Convert an RGB image to YUV.
    Args:
        image (torch.Tensor): The input image tensor in RGB format (C, H, W) with values in the range [0, 255].
    Returns:
        torch.Tensor: The image tensor in YUV format (C, H, W).
    """
    if normalize:
        # Ensure the image is in the range [0, 1]
        image = torch.div(image, 255.0)

    # F-09: use module-level constant matrix, moved to device on demand
    conversion_matrix = _RGB_TO_YUV.to(device=image.device, dtype=image.dtype)

    # Apply the conversion matrix
    yuv_image = torch.tensordot(
        image.permute(1, 2, 0), conversion_matrix, dims=1
    ).permute(2, 0, 1)

    return yuv_image


def yuv_to_rgb(image, normalize=False):
    """
    Convert a YUV image to RGB.
    Args:
        image (torch.Tensor): The input image tensor in YUV format (C, H, W) with values in the range [0, 1].
    Returns:
        torch.Tensor: The image tensor in RGB format (C, H, W).
    """
    # F-09: use module-level constant matrix, moved to device on demand
    conversion_matrix = _YUV_TO_RGB.to(device=image.device, dtype=image.dtype)

    # Apply the conversion matrix
    rgb_image = torch.tensordot(
        image.permute(1, 2, 0), conversion_matrix, dims=1
    ).permute(2, 0, 1)

    # Ensure the image is in the range [0, 1]
    rgb_image = torch.clamp(rgb_image, 0, 1)

    if normalize:
        rgb_image = torch.mul(rgb_image, 255.0)

    return rgb_image


def rgb_to_lab(rgb, normalize=False):
    # Assume rgb is in (C, H, W) format and values are in [0, 1]
    if normalize:
        rgb = rgb / 255.0

    # Transpose to (H, W, C) for processing
    rgb = rgb.permute(1, 2, 0).contiguous()

    # Linearization (Gamma Correction)
    mask = rgb > 0.04045
    rgb_linear = torch.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)

    # Conversion from RGB to XYZ
    rgb_linear = rgb_linear.view(-1, 3)
    # F-09: use module-level constant, moved to device on demand
    matrix_rgb_to_xyz = _RGB_TO_XYZ.to(dtype=rgb.dtype, device=rgb.device)

    xyz = torch.matmul(rgb_linear, matrix_rgb_to_xyz.T)

    # Normalize by D65 white point
    # F-09: use module-level constant, moved to device on demand
    white_point = _XYZ_WHITE_D65.to(dtype=xyz.dtype, device=xyz.device)
    xyz = xyz / white_point

    # Conversion from XYZ to LAB
    epsilon = 0.008856
    kappa = 903.3

    mask = xyz > epsilon
    f_xyz = torch.where(mask, xyz ** (1 / 3), (kappa * xyz + 16) / 116)

    L = (116 * f_xyz[:, 1]) - 16
    a = 500 * (f_xyz[:, 0] - f_xyz[:, 1])
    b = 200 * (f_xyz[:, 1] - f_xyz[:, 2])

    lab = torch.stack([L, a, b], dim=1)
    lab = lab.view(rgb.shape[0], rgb.shape[1], 3)  # (H, W, 3)
    lab = lab.permute(2, 0, 1)  # Back to (C, H, W)

    return lab


def lab_to_rgb(lab, normalize=False):
    # Assume lab is in (C, H, W) format
    if lab.dim() != 3 or lab.shape[0] != 3:
        raise ValueError("LAB tensor must have shape (3, H, W)")

    # Transpose to (H, W, C)
    lab = lab.permute(1, 2, 0).contiguous()

    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    # Conversion from LAB to XYZ
    epsilon = 0.008856
    kappa = 903.3

    fy = (L + 16) / 116
    fx = fy + (a / 500)
    fz = fy - (b / 200)

    fx3 = fx**3
    fz3 = fz**3

    x = torch.where(fx3 > epsilon, fx3, (116 * fx - 16) / kappa)
    y = torch.where(L > (kappa * epsilon), ((L + 16) / 116) ** 3, L / kappa)
    z = torch.where(fz3 > epsilon, fz3, (116 * fz - 16) / kappa)

    # Denormalize by D65 white point
    # F-09: use module-level constant, moved to device on demand
    white_point = _XYZ_WHITE_D65.to(dtype=lab.dtype, device=lab.device)
    xyz = torch.stack([x, y, z], dim=2) * white_point

    # Conversion from XYZ to RGB
    xyz = xyz.view(-1, 3)
    # F-09: use module-level constant, moved to device on demand
    matrix_xyz_to_rgb = _XYZ_TO_RGB.to(dtype=lab.dtype, device=lab.device)

    rgb_linear = torch.matmul(xyz, matrix_xyz_to_rgb.T)

    # Apply gamma correction
    mask = rgb_linear > 0.0031308
    rgb = torch.where(
        mask, 1.055 * (rgb_linear ** (1 / 2.4)) - 0.055, 12.92 * rgb_linear
    )

    # Reshape back to image format
    rgb = rgb.view(lab.shape[0], lab.shape[1], 3)
    rgb = torch.clamp(rgb, 0.0, 1.0)
    rgb = rgb.permute(2, 0, 1)  # Back to (C, H, W)

    if normalize:
        rgb = rgb * 255.0

    return rgb


def rgb_to_hsv(image):
    device = (
        image.device
    )  # Ensure operations happen on the same device as the input image

    # Convert image to float if needed
    image = image.float() / 255.0 if image.dtype == torch.uint8 else image.float()

    r, g, b = image[0], image[1], image[2]  # Split the RGB channels

    max_val, _ = torch.max(
        image, dim=0
    )  # Max value per pixel across RGB channels, shape [512, 512]
    min_val, _ = torch.min(
        image, dim=0
    )  # Min value per pixel across RGB channels, shape [512, 512]
    delta = max_val - min_val  # Difference between max and min, shape [512, 512]

    # Initialize Hue, Saturation, and Value tensors as float32
    h = torch.zeros_like(max_val, dtype=torch.float32).to(device)
    s = torch.zeros_like(max_val, dtype=torch.float32).to(device)
    v = max_val  # Value is max_val (no need to change dtype)

    # Avoid division by zero: only compute where delta != 0
    mask = delta != 0

    # Hue calculation based on which color channel is the maximum
    r_mask = max_val == r
    g_mask = max_val == g
    b_mask = max_val == b

    h[mask & r_mask] = ((g - b) / delta % 6)[mask & r_mask]
    h[mask & g_mask] = (((b - r) / delta) + 2)[mask & g_mask]
    h[mask & b_mask] = (((r - g) / delta) + 4)[mask & b_mask]

    h = h * 60.0  # Scale hue to [0, 360] range
    h = h / 360.0  # Normalize hue to [0, 1]

    # Saturation calculation: only compute where max_val != 0
    s[max_val != 0] = (delta / max_val)[max_val != 0]

    # Stack the HSV channels together
    hsv_image = torch.stack([h, s, v], dim=0)

    return hsv_image


def hsv_to_rgb(hsv_image):
    device = (
        hsv_image.device
    )  # Ensure operations happen on the same device as the input image

    h, s, v = hsv_image[0], hsv_image[1], hsv_image[2]  # Split the HSV channels

    h = h * 360.0  # Convert hue back to [0, 360] range

    c = v * s  # Chroma
    x = c * (1 - torch.abs((h / 60.0) % 2 - 1))  # Second largest component of the color
    m = v - c  # Match value

    # Initialize r, g, b with zeros
    r = torch.zeros_like(h, device=device)
    g = torch.zeros_like(h, device=device)
    b = torch.zeros_like(h, device=device)

    # Conditions for different hue ranges
    h1 = (0 <= h) & (h < 60)
    h2 = (60 <= h) & (h < 120)
    h3 = (120 <= h) & (h < 180)
    h4 = (180 <= h) & (h < 240)
    h5 = (240 <= h) & (h < 300)
    h6 = (300 <= h) & (h < 360)

    # Apply the color transformation logic based on hue ranges
    r[h1] = c[h1]
    g[h1] = x[h1]
    b[h1] = 0

    r[h2] = x[h2]
    g[h2] = c[h2]
    b[h2] = 0

    r[h3] = 0
    g[h3] = c[h3]
    b[h3] = x[h3]

    r[h4] = 0
    g[h4] = x[h4]
    b[h4] = c[h4]

    r[h5] = x[h5]
    g[h5] = 0
    b[h5] = c[h5]

    r[h6] = c[h6]
    g[h6] = 0
    b[h6] = x[h6]

    # Add m to match the value and scale the RGB channels back to [0, 1]
    r = r + m
    g = g + m
    b = b + m

    # Stack the RGB channels together
    rgb_image = torch.stack([r, g, b], dim=0)

    return rgb_image


def sharpen(img):
    device = img.device  # Ensure we use the same device

    # Convert img to float and normalize it
    img = img.float() / 255.0

    # Gaussian smoothing using PyTorch's functional API (approximation of Gaussian blur)
    # F-07: pass sigma as keyword arg; the first positional param is sigma, second is kernel_size
    gauss_kernel = get_gaussian_kernel(sigma=1.5, kernel_size=5).to(
        device
    )  # Create a Gaussian kernel for blurring
    img = img.unsqueeze(0)  # Add batch dimension for convolution
    gauss_out = torch.nn.functional.conv2d(
        img, gauss_kernel, padding=2, groups=img.size(1)
    )
    gauss_out = gauss_out.squeeze(0)  # Remove batch dimension

    alpha = 1.5
    img_out = (img.squeeze(0) - gauss_out) * alpha + img.squeeze(0)

    # Clamp values between 0 and 1, then scale back to [0, 255]
    img_out = torch.clamp(img_out, 0.0, 1.0) * 255.0

    return img_out.to(torch.uint8)


def swap_light_touch_chw_uint8(swap_chw: torch.Tensor, parameters: dict) -> torch.Tensor:
    """Lightweight post-swap enhancement (no neural net): optional USM + CLAHE on L (Kornia).

    Expects ``swap_chw`` as ``uint8`` ``[C,H,W]`` (typically 3×512×512). Returns same dtype/device.
    """
    if swap_chw.dim() != 3 or swap_chw.shape[0] != 3:
        return swap_chw
    try:
        usm = float(parameters.get("SwapLightTouchUSMAmountDecimalSlider", 0) or 0)
    except (TypeError, ValueError):
        usm = 0.0
    clahe_on = bool(parameters.get("SwapLightTouchClaheEnableToggle", False))
    try:
        clahe_clip = (
            float(parameters.get("SwapLightTouchClaheClipDecimalSlider", 1.5) or 0)
            if clahe_on
            else 0.0
        )
    except (TypeError, ValueError):
        clahe_clip = 0.0
    try:
        clahe_blend = float(parameters.get("SwapLightTouchClaheBlendDecimalSlider", 0.3))
    except (TypeError, ValueError):
        clahe_blend = 0.3
    clahe_blend = max(0.0, min(1.0, clahe_blend))
    try:
        usm_sigma = float(parameters.get("SwapLightTouchUSMSigmaDecimalSlider", 1.0))
    except (TypeError, ValueError):
        usm_sigma = 1.0
    usm_sigma = max(0.1, min(3.0, usm_sigma))
    if usm <= 0 and clahe_clip <= 0:
        return swap_chw

    dev = swap_chw.device
    orig_dtype = swap_chw.dtype
    x = swap_chw.float()
    if orig_dtype == torch.uint8:
        x = x / 255.0
    else:
        x = x.clamp(0, 255) / 255.0

    with torch.no_grad():
        if clahe_clip > 0:
            try:
                import kornia.color as _kc
                import kornia.enhance as _ke
            except ImportError:
                pass
            else:
                im = x.unsqueeze(0).clamp(0, 1)
                lab = _kc.rgb_to_lab(im)
                L = lab[:, 0:1, :, :] / 100.0
                Leq = _ke.equalize_clahe(
                    L,
                    clip_limit=clahe_clip,
                    grid_size=(4, 4),
                    slow_and_differentiable=False,
                ).clamp(0, 1)
                Lb = clahe_blend * Leq + (1.0 - clahe_blend) * L
                lab2 = torch.cat([Lb * 100.0, lab[:, 1:, :, :]], dim=1)
                x = _kc.lab_to_rgb(lab2).squeeze(0).clamp(0, 1)

        if usm > 0:
            blur = v2.functional.gaussian_blur(
                x.unsqueeze(0), kernel_size=[5, 5], sigma=[usm_sigma, usm_sigma]
            ).squeeze(0)
            x = (x + usm * (x - blur)).clamp(0, 1)

    out = (x * 255.0).clamp(0, 255)
    if orig_dtype == torch.uint8:
        return out.to(torch.uint8).to(device=dev)
    return out.to(device=dev, dtype=orig_dtype)


def get_gaussian_kernel(sigma, kernel_size=5):
    """Create a 2D Gaussian kernel for convolution."""
    coords = torch.arange(kernel_size, dtype=torch.float32)
    coords -= (kernel_size - 1) / 2.0

    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g /= g.sum()

    g_kernel = torch.outer(g, g)
    g_kernel = g_kernel.unsqueeze(0).unsqueeze(0)  # Make it 4D for convolution
    return g_kernel.expand(3, 1, kernel_size, kernel_size)  # Apply to each channels


# Live Portrait
# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_pt2_from_pt101(pt101, use_lip=True):
    """
    parsing the 2 points according to the 101 points, which cancels the roll
    """
    # the former version use the eye center, but it is not robust, now use interpolation
    pt_left_eye = np.mean(pt101[[39, 42, 45, 48]], axis=0)  # left eye center
    pt_right_eye = np.mean(pt101[[51, 54, 57, 60]], axis=0)  # right eye center

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt101[75] + pt101[81]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


def parse_pt2_from_pt98(pt98, use_lip=True, use_mean_eyes=False):
    """
    parsing the 2 points according to the 98 points, which cancels the roll
    """
    if use_mean_eyes:
        pt_left_eye = np.mean(
            pt98[[66, 60, 62, 64]], axis=0
        )  # Average of left eye points
        pt_right_eye = np.mean(
            pt98[[74, 68, 70, 72]], axis=0
        )  # Average of right eye points
    else:
        pt_left_eye = pt98[96]  # Specific left eye point
        pt_right_eye = pt98[97]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt98[76] + pt98[82]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_pt2_from_pt106(pt106, use_lip=True, use_mean_eyes=False):
    """
    parsing the 2 points according to the 106 points, which cancels the roll
    """
    if use_mean_eyes:
        pt_left_eye = np.mean(
            pt106[[33, 35, 40, 39]], axis=0
        )  # Average of left eye points
        pt_right_eye = np.mean(
            pt106[[87, 89, 94, 93]], axis=0
        )  # Average of right eye points
    else:
        pt_left_eye = pt106[38]  # Specific left eye point
        pt_right_eye = pt106[88]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt106[52] + pt106[61]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_pt2_from_pt203(pt203, use_lip=True, use_mean_eyes=False):
    """
    parsing the 2 points according to the 203 points, which cancels the roll
    """
    if use_mean_eyes:
        pt_left_eye = np.mean(
            pt203[[0, 6, 12, 18]], axis=0
        )  # Average of left eye points
        pt_right_eye = np.mean(
            pt203[[24, 30, 36, 42]], axis=0
        )  # Average of right eye points
    else:
        pt_left_eye = pt203[197]  # Specific left eye point
        pt_right_eye = pt203[198]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt203[48] + pt203[66]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


def parse_pt2_from_pt478(pt478, use_lip=True, use_mean_eyes=False):
    """
    parsing the 2 points according to the 203 points, which cancels the roll
    """
    if use_mean_eyes:
        pt_left_eye = np.mean(
            pt478[[472, 471, 470, 469]], axis=0
        )  # Average of left eye points
        pt_right_eye = np.mean(
            pt478[[477, 476, 475, 474]], axis=0
        )  # Average of right eye points
    else:
        pt_left_eye = pt478[468]  # Specific left eye point
        pt_right_eye = pt478[473]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt478[61] + pt478[291]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


def parse_pt2_from_pt314(pt314, use_lip=True, use_mean_eyes=False):
    """
    parsing the 2 points according to TUFA's dense 314 points, which cancels the roll

    Indices come from the anchor correspondence documented above
    convert_face_landmark_314_to_5. Without this branch parse_pt2_from_pt_x would fall
    into its ``shape[0] > 101`` case and read the first 101 points as if they were the
    101-point topology, which for this x-sorted set is the left third of the face.
    """
    if use_mean_eyes:
        pt_left_eye = np.mean(pt314[LANDMARK_314_EYE_LEFT_CORNERS], axis=0)
        pt_right_eye = np.mean(pt314[LANDMARK_314_EYE_RIGHT_CORNERS], axis=0)
    else:
        pt_left_eye = pt314[LANDMARK_314_EYE_LEFT]  # Specific left eye point
        pt_right_eye = pt314[LANDMARK_314_EYE_RIGHT]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (
            pt314[LANDMARK_314_LIP_LEFT] + pt314[LANDMARK_314_LIP_RIGHT]
        ) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


def parse_pt2_from_pt68(pt68, use_lip=True):
    """
    parsing the 2 points according to the 68 points, which cancels the roll
    """
    lm_idx = np.array([31, 37, 40, 43, 46, 49, 55], dtype=np.int32) - 1
    if use_lip:
        pt5 = np.stack(
            [
                np.mean(pt68[lm_idx[[1, 2]], :], 0),  # left eye
                np.mean(pt68[lm_idx[[3, 4]], :], 0),  # right eye
                pt68[lm_idx[0], :],  # nose
                pt68[lm_idx[5], :],  # lip
                pt68[lm_idx[6], :],  # lip
            ],
            axis=0,
        )

        pt2 = np.stack([(pt5[0] + pt5[1]) / 2, (pt5[3] + pt5[4]) / 2], axis=0)
    else:
        pt2 = np.stack(
            [
                np.mean(pt68[lm_idx[[1, 2]], :], 0),  # left eye
                np.mean(pt68[lm_idx[[3, 4]], :], 0),  # right eye
            ],
            axis=0,
        )

    return pt2


def parse_pt2_from_pt5(pt5, use_lip=True):
    """
    parsing the 2 points according to the 5 points, which cancels the roll
    """
    pt_left_eye = pt5[0]  # Specific left eye point
    pt_right_eye = pt5[1]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt5[3] + pt5[4]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


def parse_pt2_from_pt9(pt9, use_lip=True):
    """
    parsing the 2 points according to the 9 points, which cancels the roll
    ['right eye right', 'right eye left', 'left eye right', 'left eye left', 'nose tip', 'lip right', 'lip left', 'upper lip', 'lower lip']
    """
    if use_lip:
        pt2 = np.stack(
            [
                (pt9[2] + pt9[3]) / 2,  # eye center (left+right eye avg)
                (pt9[5] + pt9[6]) / 2,  # lip center
            ],
            axis=0,
        )
    else:
        pt2 = np.stack(
            [
                (pt9[2] + pt9[3]) / 2,
                (pt9[0] + pt9[1]) / 2,
            ],
            axis=0,
        )

    return pt2


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_pt2_from_pt_x(pts, use_lip=True, use_mean_eyes=False):
    if pts.shape[0] == 101:
        pt2 = parse_pt2_from_pt101(pts, use_lip=use_lip)
    elif pts.shape[0] == 106:
        pt2 = parse_pt2_from_pt106(pts, use_lip=use_lip, use_mean_eyes=use_mean_eyes)
    elif pts.shape[0] == 68:
        pt2 = parse_pt2_from_pt68(pts, use_lip=use_lip)
    elif pts.shape[0] == 5:
        pt2 = parse_pt2_from_pt5(pts, use_lip=use_lip)
    elif pts.shape[0] == 203:
        pt2 = parse_pt2_from_pt203(pts, use_lip=use_lip, use_mean_eyes=use_mean_eyes)
    elif pts.shape[0] == 98:
        pt2 = parse_pt2_from_pt98(pts, use_lip=use_lip, use_mean_eyes=use_mean_eyes)
    elif pts.shape[0] == 478:
        pt2 = parse_pt2_from_pt478(pts, use_lip=use_lip, use_mean_eyes=use_mean_eyes)
    elif pts.shape[0] == 314:
        pt2 = parse_pt2_from_pt314(pts, use_lip=use_lip, use_mean_eyes=use_mean_eyes)
    elif pts.shape[0] > 101:
        # take the first 101 points
        pt2 = parse_pt2_from_pt101(pts[:101], use_lip=use_lip)
    elif pts.shape[0] == 9:
        pt2 = parse_pt2_from_pt9(pts, use_lip=use_lip)
    else:
        raise Exception(f"Unknow shape: {pts.shape}")

    if not use_lip:
        # NOTE: to compile with the latter code, need to rotate the pt2 90 degrees clockwise manually
        v = pt2[1] - pt2[0]
        pt2[1, 0] = pt2[0, 0] - v[1]
        pt2[1, 1] = pt2[0, 1] + v[0]

    return pt2


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_rect_from_landmark(
    pts,
    scale=1.5,
    need_square=True,
    vx_ratio=0,
    vy_ratio=0,
    use_deg_flag=False,
    **kwargs,
):
    """parsing center, size, angle from 101/68/5/x landmarks
    vx_ratio: the offset ratio along the pupil axis x-axis, multiplied by size
    vy_ratio: the offset ratio along the pupil axis y-axis, multiplied by size, which is used to contain more forehead area

    judge with pts.shape
    """
    pt2 = parse_pt2_from_pt_x(
        pts,
        use_lip=kwargs.get("use_lip", True),
        use_mean_eyes=kwargs.get("use_mean_eyes", False),
    )

    uy = pt2[1] - pt2[0]
    norm_uy = np.linalg.norm(uy)
    if norm_uy <= 1e-3:
        uy = np.array([0, 1], dtype=np.float32)
    else:
        uy /= norm_uy
    ux = np.array((uy[1], -uy[0]), dtype=np.float32)

    # the rotation degree of the x-axis, the clockwise is positive, the counterclockwise is negative (image coordinate system)
    # print(uy)
    # print(ux)
    # F-15: clamp acos argument to [-1, 1] to prevent domain errors from floating-point drift
    angle = acos(max(-1.0, min(1.0, ux[0])))
    if ux[1] < 0:
        angle = -angle

    # rotation matrix
    M = np.array([ux, uy])

    # calculate the size which contains the angle degree of the bbox, and the center
    center0 = np.mean(pts, axis=0)
    rpts = (pts - center0) @ M.T  # (M @ P.T).T = P @ M.T
    lt_pt = np.min(rpts, axis=0)
    rb_pt = np.max(rpts, axis=0)
    center1 = (lt_pt + rb_pt) / 2

    size = rb_pt - lt_pt
    if need_square:
        m = max(size[0], size[1])
        size[0] = m
        size[1] = m

    size *= scale  # scale size
    center = (
        center0 + ux * center1[0] + uy * center1[1]
    )  # counterclockwise rotation, equivalent to M.T @ center1.T
    center = (
        center + ux * (vx_ratio * size) + uy * (vy_ratio * size)
    )  # considering the offset in vx and vy direction

    if use_deg_flag:
        angle = degrees(angle)

    return center, size, angle


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_bbox_from_landmark(pts, **kwargs):
    center, size, angle = parse_rect_from_landmark(pts, **kwargs)
    cx, cy = center
    w, h = size

    # calculate the vertex positions before rotation
    bbox = np.array(
        [
            [cx - w / 2, cy - h / 2],  # left, top
            [cx + w / 2, cy - h / 2],
            [cx + w / 2, cy + h / 2],  # right, bottom
            [cx - w / 2, cy + h / 2],
        ],
        dtype=np.float32,
    )

    # construct rotation matrix
    bbox_rot = bbox.copy()
    R = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        dtype=np.float32,
    )

    # calculate the relative position of each vertex from the rotation center, then rotate these positions, and finally add the coordinates of the rotation center
    bbox_rot = (bbox_rot - center) @ R.T + center

    return {
        "center": center,  # 2x1
        "size": size,  # scalar
        "angle": angle,  # rad, counterclockwise
        "bbox": bbox,  # 4x2
        "bbox_rot": bbox_rot,  # 4x2
    }


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def _estimate_similar_transform_from_pts(
    pts, dsize, scale=1.5, vx_ratio=0, vy_ratio=-0.1, flag_do_rot=True, **kwargs
):
    """calculate the affine matrix of the cropped image from sparse points, the original image to the cropped image, the inverse is the cropped image to the original image
    pts: landmark, 101 or 68 points or other points, Nx2
    scale: the larger scale factor, the smaller face ratio
    vx_ratio: x shift
    vy_ratio: y shift, the smaller the y shift, the lower the face region
    rot_flag: if it is true, conduct correction
    """
    center, size, angle = parse_rect_from_landmark(
        pts,
        scale=scale,
        vx_ratio=vx_ratio,
        vy_ratio=vy_ratio,
        use_lip=kwargs.get("use_lip", True),
        use_mean_eyes=kwargs.get("use_mean_eyes", False),
    )

    s = dsize / size[0]  # scale
    tgt_center = np.array([dsize / 2, dsize / 2], dtype=np.float32)  # center of dsize

    if flag_do_rot:
        costheta, sintheta = cos(angle), sin(angle)
        cx, cy = center[0], center[1]  # ori center
        tcx, tcy = tgt_center[0], tgt_center[1]  # target center
        # need to infer
        M_INV = np.array(
            [
                [s * costheta, s * sintheta, tcx - s * (costheta * cx + sintheta * cy)],
                [
                    -s * sintheta,
                    s * costheta,
                    tcy - s * (-sintheta * cx + costheta * cy),
                ],
            ],
            dtype=np.float32,
        )
    else:
        M_INV = np.array(
            [
                [s, 0, tgt_center[0] - s * center[0]],
                [0, s, tgt_center[1] - s * center[1]],
            ],
            dtype=np.float32,
        )

    M_INV_H = np.vstack([M_INV, np.array([0, 0, 1])])
    M = np.linalg.inv(M_INV_H)

    # M_INV is from the original image to the cropped image, M is from the cropped image to the original image
    return M_INV, M[:2, ...]


def warp_face_by_face_landmark_x(img, pts, **kwargs):
    """
    OPTIMIZED: Uses Kornia (GPU) instead of torchvision+scikit-image for affine transformation.
    Eliminates CPU-bound trigonometry and matrix decomposition bottlenecks.
    """
    dsize = kwargs.get("dsize", 224)  # Default LivePortrait size
    scale = kwargs.get("scale", 1.5)
    vy_ratio = kwargs.get("vy_ratio", -0.1)
    # Out-of-bounds sampling fill. Defaults to "zeros" (unchanged behaviour).
    # Callers that crop with a wide scale and/or a face near the image edge
    # (e.g. the VR180 perspective crops fed to PerformRecast) can pass
    # "border" to replicate edge pixels instead of producing black borders,
    # which otherwise yield all/mostly-black face crops.
    padding_mode = kwargs.get("padding_mode", "zeros")

    # Pad image if necessary
    img = pad_image_by_size(img, dsize)

    # Calculate matrix from landmarks (Fast CPU operation, no bottleneck here)
    M_o2c, M_c2o = _estimate_similar_transform_from_pts(
        pts,
        dsize=dsize,
        scale=scale,
        vy_ratio=vy_ratio,
        flag_do_rot=kwargs.get("flag_do_rot", True),
    )

    # 100% GPU Warping using Kornia
    # Bypasses the slow t = trans.SimilarityTransform() completely
    warped_img = transform_img_kgm(
        img.float(), M_o2c, dsize=dsize, padding_mode=padding_mode
    )

    # Ensure we return the original dtype (usually uint8 or float32 depending on pipeline)
    warped_img = warped_img.to(img.dtype)

    return warped_img, M_o2c, M_c2o


def create_faded_inner_mask(
    size, border_thickness, fade_thickness, blur_radius=3, device="cuda"
):
    """
    Create a mask with a thick black border and a faded white center towards the border (optimized version).
    The white edges are smoothed using Gaussian blur.

    Parameters:
    - size: Tuple (height, width) for the mask size.
    - border_thickness: The thickness of the outer black border.
    - fade_thickness: The thickness over which the white center fades into the black border.
    - blur_radius: The radius for the Gaussian blur to smooth the white edges.
    - device: Device to perform the computation ('cuda' for GPU, 'cpu' for CPU).

    Returns:
    - mask: A PyTorch tensor containing the mask.
    """
    height, width = size
    mask = torch.zeros(
        (height, width), dtype=torch.float32, device=device
    )  # Start with a black mask

    # Define the inner region
    inner_start = border_thickness
    inner_end_x = width - border_thickness
    inner_end_y = height - border_thickness

    # Create grid for distance calculations on the specified device
    y_indices, x_indices = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )

    # Calculate distances to the nearest border for each point
    dist_to_left = x_indices - inner_start
    dist_to_right = inner_end_x - x_indices - 1
    dist_to_top = y_indices - inner_start
    dist_to_bottom = inner_end_y - y_indices - 1

    # Calculate minimum distance to any border
    dist_to_border = torch.minimum(
        torch.minimum(dist_to_left, dist_to_right),
        torch.minimum(dist_to_top, dist_to_bottom),
    )

    # Mask inside the fading region
    fade_region = (dist_to_border >= 0) & (dist_to_border < fade_thickness)
    mask[fade_region] = dist_to_border[fade_region] / fade_thickness

    # Mask in the full white region
    white_region = dist_to_border >= fade_thickness
    mask[white_region] = 1.0

    # Apply Gaussian blur to smooth the white edges
    mask = mask[None, None, :, :]  # Aggiungi batch e channel
    mask = torchvision.transforms.functional.gaussian_blur(
        mask, kernel_size=(blur_radius, blur_radius), sigma=(blur_radius / 2)
    )
    mask = mask[0, 0, :, :]  # Rimuovi batch e channel

    return mask


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def prepare_paste_back(
    mask_crop, crop_M_c2o, dsize, interpolation=v2.InterpolationMode.BILINEAR
):
    """
    OPTIMIZED: prepare mask for later image paste back using direct GPU warping (Kornia).
    """
    # pad image by image size
    mask_crop = pad_image_by_size(mask_crop, (dsize[0], dsize[1]))

    # Use Kornia to warp the mask back to original space in one GPU pass
    mask_ori = transform_img_kgm(mask_crop.float(), crop_M_c2o, dsize=dsize)

    return mask_ori


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def paste_back(
    img_crop, M_c2o, img_ori, mask_ori, interpolation=v2.InterpolationMode.BILINEAR
):
    """
    OPTIMIZED: paste back the image using Kornia for Affine Transform
    and PyTorch in-place operations for blending to save VRAM and latency.
    """
    dsize = (img_ori.shape[1], img_ori.shape[2])

    # pad image by image size
    img_crop = pad_image_by_size(img_crop, dsize)

    # Transform the crop back to the original image space using Kornia
    output = transform_img_kgm(img_crop.float(), M_c2o, dsize=dsize)

    # F-03: clone before in-place ops to avoid mutating the caller's tensor
    img_ori_float = img_ori.clone().float()

    # Highly optimized in-place blending to avoid memory fragmentation
    # output = mask_ori * output + (1 - mask_ori) * img_ori
    output.mul_(mask_ori)
    output.add_(img_ori_float.mul_(1.0 - mask_ori))

    # Clamp and convert back to uint8
    output.clamp_(0, 255)

    return output.to(torch.uint8)


def paste_back_adv(
    img_crop, M_c2o, img, mask_crop, interpolation=v2.InterpolationMode.BILINEAR
):
    """
    Paste back the transformed cropped image onto the original image with a mask.

    Parameters:
    - img_crop (torch.Tensor: float32): Cropped image tensor (C x H x W).
    - M_c2o (numpy array): Rotation/Translation matrix.
    - img (torch.Tensor: uint8): Original image tensor (C x H x W).
    - mask_crop (torch.Tensor: float32): Mask image tensor (1 x H x W) con bordi sfumati.
    - interpolation: InterpolationMode.

    Returns:
    - img (torch.Tensor: uint8): Modified image tensor.
    """

    tform = trans.SimilarityTransform()
    tform.params[0:2] = M_c2o
    # F-04: use actual img_crop dimensions instead of hardcoded 512
    crop_h, crop_w = img_crop.shape[1], img_crop.shape[2]
    corners = np.array(
        [[0, 0], [0, crop_h - 1], [crop_w - 1, 0], [crop_w - 1, crop_h - 1]]
    )

    # Calcola i nuovi limiti
    x = M_c2o[0][0] * corners[:, 0] + M_c2o[0][1] * corners[:, 1] + M_c2o[0][2]
    y = M_c2o[1][0] * corners[:, 0] + M_c2o[1][1] * corners[:, 1] + M_c2o[1][2]

    left = max(floor(np.min(x)), 0)
    top = max(floor(np.min(y)), 0)
    right = min(ceil(np.max(x)), img.shape[2])
    bottom = min(ceil(np.max(y)), img.shape[1])

    # Converti img in float32 [0, 1]
    img = torch.clamp(img.float() / 255.0, 0, 1)

    # Trasforma img_crop senza inverso
    # F-04: use actual img_crop dimensions instead of hardcoded 512
    img_crop = v2.functional.pad(
        img_crop,
        (0, 0, img.shape[2] - img_crop.shape[2], img.shape[1] - img_crop.shape[1]),
    )
    img_crop = v2.functional.affine(
        img_crop,
        tform.rotation * 57.2958,
        (tform.translation[0], tform.translation[1]),
        tform.scale,
        0,
        interpolation=interpolation,
        center=(0, 0),
    )
    img_crop = img_crop[:, top:bottom, left:right]  # Ritaglia l'area trasformata

    # Trasforma mask_crop nello stesso modo di img_crop
    # F-04: use actual mask_crop dimensions instead of hardcoded 512
    mask_crop = v2.functional.pad(
        mask_crop,
        (0, 0, img.shape[2] - mask_crop.shape[2], img.shape[1] - mask_crop.shape[1]),
    )
    mask_crop = v2.functional.affine(
        mask_crop,
        tform.rotation * 57.2958,
        (tform.translation[0], tform.translation[1]),
        tform.scale,
        0,
        interpolation=interpolation,
        center=(0, 0),
    )
    mask_crop = mask_crop[:, top:bottom, left:right]

    # Clampa la maschera tra 0 e 1
    mask_crop = torch.clamp(mask_crop, 0, 1)

    # Crea il complemento della maschera per l'area dell'immagine originale
    mask_inv = 1 - mask_crop

    # Applica mask_crop a img_crop e mask_inv a img_diff
    img_diff = img[:, top:bottom, left:right]
    img_crop = torch.mul(mask_crop, img_crop)  # Applica la maschera sfumata al ritaglio
    img_diff = torch.mul(
        mask_inv, img_diff
    )  # Applica il complemento all'area originale

    # Somma img_crop (trasformato) all'area ritagliata dell'immagine originale
    img_crop = torch.add(img_crop, img_diff)

    # Inserisci l'area modificata nell'immagine originale (ancora in float)
    img[:, top:bottom, left:right] = img_crop

    # Alla fine converti tutto in uint8
    img = torch.clamp(img * 255.0, 0, 255).to(torch.uint8)

    return img


def paste_back_kgm(img_crop, M_c2o, img_ori, mask_ori):
    """paste back the image"""
    dsize = (img_ori.shape[1], img_ori.shape[2])

    # pad image by image size
    img_crop = pad_image_by_size(img_crop, (img_ori.shape[1], img_ori.shape[2]))

    img_crop = img_crop.float()
    img_back = transform_img_kgm(img_crop, M_c2o, dsize=dsize)
    img_back = torch.clip(mask_ori * img_back + (1 - mask_ori) * img_ori, 0, 255)

    return img_back.to(torch.uint8)


def poisson_ring_edge_blend_numpy(
    orig_roi_rgb: np.ndarray,
    standard_roi_rgb: np.ndarray,
    swap_opaque_roi_rgb: np.ndarray,
    mask_hw: np.ndarray,
    amount: float,
    mode: Optional[int] = None,
    bandwidth_0_100: float = 50.0,
    peak_scale: float = 4.0,
    mask_blur_sigma: float = 0.0,
) -> np.ndarray:
    """Blend OpenCV seamlessClone (gradient-domain) at the mask feather, keep interior standard.

    Reduces halo at the face boundary vs pure alpha composite. ``mask_hw`` is soft 0–1
    (same spatial size as ROI). Peaks influence where ``amount`` applies (feather band).

    Args:
        orig_roi_rgb: Original frame crop H×W×3 uint8 RGB.
        standard_roi_rgb: Alpha-composited swap result H×W×3 uint8 RGB.
        swap_opaque_roi_rgb: Warped swapped face (un-premultiplied) H×W×3 uint8 RGB.
        mask_hw: H×W float or H×W×1 soft mask in ROI space.
        amount: 0–1 scales how much seamless vs standard in the feather band.
        mode: ``cv2.MIXED_CLONE`` (default) or ``cv2.NORMAL_CLONE``.
        bandwidth_0_100: 0 = narrow ring (high exponent on feather weight), 100 = wide ring.
        peak_scale: Multiplier for ``m * (1-m)`` before normalization (classic value 4).
        mask_blur_sigma: Optional Gaussian σ applied to the soft mask before band weights
            (0 = off); widens the transition used only for mixing, not for seamlessClone mask.

    Returns:
        H×W×3 uint8 RGB (copy); on failure returns ``standard_roi_rgb`` unchanged.
    """
    if amount <= 0.0:
        return standard_roi_rgb
    if mode is None:
        mode = cv2.MIXED_CLONE
    if (
        orig_roi_rgb.shape != standard_roi_rgb.shape
        or orig_roi_rgb.shape != swap_opaque_roi_rgb.shape
    ):
        return standard_roi_rgb
    h, w = orig_roi_rgb.shape[:2]
    if mask_hw.ndim == 3:
        m = np.clip(mask_hw[:, :, 0], 0.0, 1.0)
    else:
        m = np.clip(mask_hw, 0.0, 1.0)
    if m.shape[:2] != (h, w):
        return standard_roi_rgb

    m_band = m.astype(np.float32, copy=True)
    sig = float(max(0.0, mask_blur_sigma))
    if sig > 1e-3:
        m_band = cv2.GaussianBlur(m_band, (0, 0), sigmaX=sig, sigmaY=sig)

    mask_u8 = (m > 0.35).astype(np.uint8) * 255
    if int(mask_u8.sum()) < 64:
        return standard_roi_rgb

    M = cv2.moments(mask_u8)
    if M["m00"] < 1e-3:
        return standard_roi_rgb
    cx = int(round(M["m10"] / M["m00"]))
    cy = int(round(M["m01"] / M["m00"]))
    cx = int(np.clip(cx, 1, w - 2))
    cy = int(np.clip(cy, 1, h - 2))

    orig_bgr = cv2.cvtColor(orig_roi_rgb, cv2.COLOR_RGB2BGR)
    src_bgr = cv2.cvtColor(swap_opaque_roi_rgb, cv2.COLOR_RGB2BGR)

    try:
        seam_bgr = cv2.seamlessClone(
            src_bgr, orig_bgr.copy(), mask_u8, (cx, cy), int(mode)
        )
    except cv2.error:
        return standard_roi_rgb

    seam_rgb = cv2.cvtColor(seam_bgr, cv2.COLOR_BGR2RGB)
    bw = float(np.clip(bandwidth_0_100, 0.0, 100.0))
    # Narrow ring (bw→0): high exponent; wide (bw→100): low exponent.
    # bw=50 → exp=1.0 matches legacy ``normalize(peak_scale * m * (1-m))`` with no extra power.
    if bw <= 50.0:
        exp = 4.0 - (bw / 50.0) * 3.0
    else:
        exp = 1.0 - ((bw - 50.0) / 50.0) * 0.35
    pk = float(np.clip(peak_scale, 1.0, 12.0))
    raw = np.clip(pk * m_band * (1.0 - m_band), 0.0, None)
    bmax = float(raw.max())
    if bmax > 1e-6:
        raw = raw / bmax
    band = np.power(np.clip(raw, 0.0, 1.0), exp)
    bmax2 = float(band.max())
    if bmax2 > 1e-6:
        band = band / bmax2
    band3 = np.stack([band] * 3, axis=-1, dtype=np.float32)
    mix = np.clip(band3 * float(amount), 0.0, 1.0)
    out = (
        seam_rgb.astype(np.float32) * mix
        + standard_roi_rgb.astype(np.float32) * (1.0 - mix)
    )
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def transform_img_kgm(
    img,
    M,
    dsize,
    mode="bilinear",
    padding_mode="zeros",
    align_corners=True,
    fill_value=(0, 0, 0),
):
    """Conduct similarity or affine transformation to the image using PyTorch CUDA.

    Args:
    img (torch.Tensor): Input image tensor (C x H x W)
    M (torch.Tensor): 2x3 or 3x3 transformation matrix
    dsize (tuple[int, int]): size of the output image (height, width).
    mode(str, optional): interpolation mode to calculate output values 'bilinear' | 'nearest'. Default: "bilinear"
    align_corners (bool, optional): mode for grid_generation. Default: True
    fill_value (Tensor, optional): tensor of shape that fills the padding area. Only supported for RGB. Default: zeros(3)

    Returns:
    torch.Tensor: Transformed image
    """
    if isinstance(dsize, tuple) or isinstance(dsize, list):
        _dsize = tuple(dsize)
    else:
        _dsize = (dsize, dsize)

    if isinstance(M, np.ndarray) and padding_mode != "fill":
        return warp_affine_np(img, M, _dsize, mode, padding_mode, align_corners)

    # Convert M to a torch tensor if it is a numpy.ndarray
    if isinstance(M, np.ndarray):
        M = torch.from_numpy(M).to(img.device, dtype=img.dtype)

        # Prepare the transformation matrix
    M = M[:2, :]  # Ensure it's a 2x3 matrix

    img_transformed = kgm.warp_affine(
        src=img.unsqueeze(0),
        M=M[None],
        dsize=(_dsize[0], _dsize[1]),
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
        fill_value=fill_value,
    )
    img_transformed = img_transformed.squeeze(0)

    return img_transformed


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/live_portrait_wrapper.py
def calculate_distance_ratio(
    lmk: np.ndarray, idx1: int, idx2: int, idx3: int, idx4: int, eps: float = 1e-6
) -> np.ndarray:
    return np.linalg.norm(lmk[:, idx1] - lmk[:, idx2], axis=1, keepdims=True) / (
        np.linalg.norm(lmk[:, idx3] - lmk[:, idx4], axis=1, keepdims=True) + eps
    )


def calc_eye_close_ratio(
    lmk: np.ndarray, target_eye_ratio: np.ndarray = None
) -> np.ndarray:
    """
    Calculates the Eye Aspect Ratio (EAR) with strict projection safeguards.
    Includes Profile Occlusion Detection and Symmetric Blink Harmonization
    to completely eliminate "fisheyes" and "lazy eyes".

    Args:
        lmk: Array of shape (N, 203, 2) or (1, 203, 2) containing landmarks.
        target_eye_ratio: Optional target ratio to concatenate.

    Returns:
        np.ndarray: The safely clamped and harmonized eye ratios.
    """
    # 1. Calculate raw horizontal width of the eyes
    raw_left_width = np.linalg.norm(lmk[:, 0] - lmk[:, 12], axis=1, keepdims=True)
    raw_right_width = np.linalg.norm(lmk[:, 24] - lmk[:, 36], axis=1, keepdims=True)

    # SAFEGUARD A: Profile Occlusion Detection (The Fisheye Fix)
    # If one eye is significantly narrower horizontally than the other (< 55%),
    # the face is turned. The hidden eye's 2D landmarks are unreliable.
    left_occluded = raw_left_width < (raw_right_width * 0.55)
    right_occluded = raw_right_width < (raw_left_width * 0.55)

    # SAFEGUARD B: Clamp minimum width to prevent ZeroDivision on extreme squishing
    min_eye_width = 4.0
    left_eye_width = np.maximum(raw_left_width, min_eye_width)
    right_eye_width = np.maximum(raw_right_width, min_eye_width)

    # 2. Calculate vertical height of the eyes
    left_eye_height = np.linalg.norm(lmk[:, 6] - lmk[:, 18], axis=1, keepdims=True)
    right_eye_height = np.linalg.norm(lmk[:, 30] - lmk[:, 42], axis=1, keepdims=True)

    # 3. Calculate Base Ratios
    lefteye_close_ratio = left_eye_height / left_eye_width
    righteye_close_ratio = right_eye_height / right_eye_width

    # SAFEGUARD C: Apply Occlusion Lock
    # Force the hidden eye to perfectly mirror the visible eye's EAR.
    # This prevents the network from rendering a bulging wide-open eye.
    lefteye_close_ratio = np.where(
        left_occluded, righteye_close_ratio, lefteye_close_ratio
    )
    righteye_close_ratio = np.where(
        right_occluded, lefteye_close_ratio, righteye_close_ratio
    )

    # SAFEGUARD D: Symmetric Blink Harmonization (Anti "Lazy-Eye")
    blink_threshold = 0.28
    is_blinking = (lefteye_close_ratio < blink_threshold) & (
        righteye_close_ratio < blink_threshold
    )

    avg_ratio = (lefteye_close_ratio + righteye_close_ratio) / 2.0

    lefteye_close_ratio = np.where(is_blinking, avg_ratio, lefteye_close_ratio)
    righteye_close_ratio = np.where(is_blinking, avg_ratio, righteye_close_ratio)

    # SAFEGUARD E: Hard clamp the final ratio to biologically plausible limits.
    max_safe_ear = 0.45
    lefteye_close_ratio = np.clip(lefteye_close_ratio, 0.0, max_safe_ear)
    righteye_close_ratio = np.clip(righteye_close_ratio, 0.0, max_safe_ear)

    if target_eye_ratio is not None:
        return np.concatenate(
            [lefteye_close_ratio, righteye_close_ratio, target_eye_ratio], axis=1
        )
    else:
        return np.concatenate([lefteye_close_ratio, righteye_close_ratio], axis=1)


def laplacian_abs_mean_gray_patch_torch(
    face_chw: torch.Tensor,
    cx: int,
    cy: int,
    half_h: int,
    half_w: int,
) -> torch.Tensor:
    """Mean |Laplacian| on a small grayscale patch (C,H,W tensor). Same device as input.

    Iris/sclera usually yield higher energy than a smooth closed eyelid; used as a
    blink hint alongside landmark ratios (see ``laplacian_eye_pair_energy_torch``).
    """
    device = face_chw.device
    _, h, w = face_chw.shape
    x0 = max(0, int(cx) - int(half_w))
    x1 = min(w, int(cx) + int(half_w) + 1)
    y0 = max(0, int(cy) - int(half_h))
    y1 = min(h, int(cy) + int(half_h) + 1)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return torch.zeros((), device=device, dtype=torch.float32)

    patch = face_chw[:, y0:y1, x0:x1].float()
    if patch.numel() > 0 and torch.max(patch).item() > 1.5:
        patch = patch * (1.0 / 255.0)

    gray = 0.2989 * patch[0] + 0.5870 * patch[1] + 0.1140 * patch[2]
    g4 = gray.unsqueeze(0).unsqueeze(0)
    kernel = torch.tensor(
        [[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]],
        device=device,
        dtype=torch.float32,
    )
    lap = F.conv2d(g4, kernel, padding=1)
    return lap.abs().mean()


def laplacian_eye_pair_energy_torch(
    face_chw: torch.Tensor,
    kps_5_xy: np.ndarray,
    half_h: int = 12,
    half_w: int = 15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Laplacian texture energy near left (0) and right (1) eye centers from 5-point kps."""
    if kps_5_xy is None or len(kps_5_xy) < 2:
        return (0.0, 0.0)
    left = np.asarray(kps_5_xy[0], dtype=np.float64)
    right = np.asarray(kps_5_xy[1], dtype=np.float64)
    el = laplacian_abs_mean_gray_patch_torch(
        face_chw, int(round(left[0])), int(round(left[1])), half_h, half_w
    )
    er = laplacian_abs_mean_gray_patch_torch(
        face_chw, int(round(right[0])), int(round(right[1])), half_h, half_w
    )
    return (el, er)


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/live_portrait_wrapper.py
# def calc_lip_close_ratio(lmk: np.ndarray) -> np.ndarray:
#    return calculate_distance_ratio(lmk, 90, 102, 48, 66)
def calc_lip_close_ratio(lmk: np.ndarray) -> np.ndarray:
    """
    Calculates the Mouth Aspect Ratio (MAR) with strict projection safeguards.
    Prevents division by zero on profile faces or extreme pouting,
    which causes the lower face to collapse or the mouth to stretch unnaturally.

    Args:
        lmk: Array of shape (N, 203, 2) or (1, 203, 2) containing landmarks.

    Returns:
        np.ndarray: The clamped lip ratios to safely feed the retargeting network.
    """
    # 1. Calculate horizontal width of the mouth (Denominator)
    # Indices based on 203-point format: Left mouth corner (48), Right mouth corner (66)
    mouth_width = np.linalg.norm(lmk[:, 48] - lmk[:, 66], axis=1, keepdims=True)

    # SAFEGUARD A: Clamp minimum width to prevent MAR explosion.
    # A mouth width below 8.0 pixels implies extreme profile, heavy occlusion, or severe pout.
    min_mouth_width = 8.0
    mouth_width = np.maximum(mouth_width, min_mouth_width)

    # 2. Calculate vertical height of the lips (Numerator)
    # Indices: Upper lip center (90), Lower lip center (102)
    lip_height = np.linalg.norm(lmk[:, 90] - lmk[:, 102], axis=1, keepdims=True)

    # 3. Calculate Base Ratio
    mar = lip_height / mouth_width

    # SAFEGUARD B: Hard clamp the final ratio to biologically plausible limits (0.0 to 0.85).
    # Normal human mouth aspect ratio rarely exceeds 0.75 even when shouting or yawning.
    max_safe_mar = 0.85
    mar = np.clip(mar, 0.0, max_safe_mar)

    return mar


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/camera.py
def headpose_pred_to_degree(pred):
    """
    Converts a headpose prediction to degrees.

    Args:
        pred: (bs, 66) or (bs, 1) or other shapes.
              (bs, 66) indicates a classification task with 66 classes.

    Returns:
        degree: Converted headpose prediction in degrees if input shape is (bs, 66).
                Otherwise, returns the input as is.
    """
    # Check if pred is (bs, 66)
    if pred.ndim > 1 and pred.shape[1] == 66:
        # Get the device of the input tensor
        device = pred.device

        # Create an index tensor [0, 1, 2, ..., 65]
        idx_tensor = [idx for idx in range(0, 66)]
        idx_tensor = torch.FloatTensor(idx_tensor).to(device)

        # Apply softmax to get probabilities over the 66 classes
        pred = torch.nn.functional.softmax(pred, dim=1)

        # Calculate the weighted sum (degree estimation)
        # This step computes the sum of probabilities * indices and scales the result
        degree = torch.sum(pred * idx_tensor, axis=1) * 3 - 97.5

        return degree

    # If input is not (bs, 66), return it unchanged
    return pred


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/camera.py
def get_rotation_matrix(pitch_, yaw_, roll_):
    """The input angles are in degrees"""

    # If the inputs are scalar or lists, convert them to tensors
    if not isinstance(pitch_, torch.Tensor):
        pitch_ = torch.tensor(pitch_)
    if not isinstance(yaw_, torch.Tensor):
        yaw_ = torch.tensor(yaw_)
    if not isinstance(roll_, torch.Tensor):
        roll_ = torch.tensor(roll_)

    # Convert degrees to radians
    pitch = pitch_ / 180 * torch.pi
    yaw = yaw_ / 180 * torch.pi
    roll = roll_ / 180 * torch.pi

    # Get the device (either CPU or GPU)
    device = pitch.device

    # If the tensors are one-dimensional, add an extra dimension
    if pitch.ndim == 1:
        pitch = pitch.unsqueeze(1)
    if yaw.ndim == 1:
        yaw = yaw.unsqueeze(1)
    if roll.ndim == 1:
        roll = roll.unsqueeze(1)

    # Calculate rotation matrices for pitch, yaw, and roll
    bs = pitch.shape[0]  # Batch size
    ones = torch.ones([bs, 1]).to(device)
    zeros = torch.zeros([bs, 1]).to(device)

    # Rotation matrix around x-axis (pitch)
    rot_x = torch.cat(
        [
            ones,
            zeros,
            zeros,
            zeros,
            torch.cos(pitch),
            -torch.sin(pitch),
            zeros,
            torch.sin(pitch),
            torch.cos(pitch),
        ],
        dim=1,
    ).reshape([bs, 3, 3])

    # Rotation matrix around y-axis (yaw)
    rot_y = torch.cat(
        [
            torch.cos(yaw),
            zeros,
            torch.sin(yaw),
            zeros,
            ones,
            zeros,
            -torch.sin(yaw),
            zeros,
            torch.cos(yaw),
        ],
        dim=1,
    ).reshape([bs, 3, 3])

    # Rotation matrix around z-axis (roll)
    rot_z = torch.cat(
        [
            torch.cos(roll),
            -torch.sin(roll),
            zeros,
            torch.sin(roll),
            torch.cos(roll),
            zeros,
            zeros,
            zeros,
            ones,
        ],
        dim=1,
    ).reshape([bs, 3, 3])

    # Combine the rotations (z, y, x)
    rot = rot_z @ rot_y @ rot_x

    # Return the transposed rotation matrix
    return rot.permute(0, 2, 1)  # transpose


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/live_portrait_wrapper.py
def transform_keypoint(kp_info: dict):
    """
    Transforms the keypoints using the pose (pitch, yaw, roll), shift (translation), and expression deformation.

    Args:
        kp_info: A dictionary containing the following keys:
            - 'kp': Tensor of shape (bs, k, 3), the keypoints.
            - 'pitch', 'yaw', 'roll': Tensors representing head pose angles.
            - 't': Translation vector (bs, 3).
            - 'exp': Expression deformation vector (bs, k, 3).
            - 'scale': Scaling factor.

    Returns:
        kp_transformed: Transformed keypoints of shape (bs, k, 3).
    """
    kp = kp_info["kp"]  # (bs, k, 3) keypoints
    pitch, yaw, roll = kp_info["pitch"], kp_info["yaw"], kp_info["roll"]
    t, exp = kp_info["t"], kp_info["exp"]
    scale = kp_info["scale"]

    # Convert pose angles to degrees
    pitch = headpose_pred_to_degree(pitch)
    yaw = headpose_pred_to_degree(yaw)
    roll = headpose_pred_to_degree(roll)

    # Determine the batch size
    bs = kp.shape[0]

    # Determine the number of keypoints
    if kp.ndim == 2:
        num_kp = kp.shape[1] // 3  # For shape (bs, num_kpx3)
    else:
        num_kp = kp.shape[1]  # For shape (bs, num_kp, 3)

    # Get the rotation matrix based on pitch, yaw, and roll
    rot_mat = get_rotation_matrix(pitch, yaw, roll)  # (bs, 3, 3)

    # Apply the transformation: s * (R * x_c,s + exp) + t
    kp_transformed = kp.view(bs, num_kp, 3) @ rot_mat + exp.view(bs, num_kp, 3)
    kp_transformed *= scale[..., None]  # Apply scaling

    # Apply translation, only to x and y (ignore z)
    kp_transformed[:, :, 0:2] += t[:, None, 0:2]

    return kp_transformed


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_eyeball_direction(
    eyeball_direction_x, eyeball_direction_y, delta_new, **kwargs
):
    if eyeball_direction_x > 0:
        delta_new[0, 11, 0] += eyeball_direction_x * 0.0007
        delta_new[0, 15, 0] += eyeball_direction_x * 0.001
    else:
        delta_new[0, 11, 0] += eyeball_direction_x * 0.001
        delta_new[0, 15, 0] += eyeball_direction_x * 0.0007

    delta_new[0, 11, 1] += eyeball_direction_y * -0.0005
    delta_new[0, 15, 1] += eyeball_direction_y * -0.0006
    blink = -eyeball_direction_y / 2.0

    delta_new[0, 11, 1] += blink * -0.0005
    delta_new[0, 13, 1] += blink * 0.0004
    delta_new[0, 15, 1] += blink * -0.0006
    delta_new[0, 16, 1] += blink * 0.00025

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_smile(smile, delta_new, **kwargs):
    delta_new[0, 20, 1] += smile * -0.01
    delta_new[0, 14, 1] += smile * -0.02
    delta_new[0, 17, 1] += smile * 0.0065
    delta_new[0, 17, 2] += smile * 0.003
    delta_new[0, 13, 1] += smile * -0.00275
    delta_new[0, 16, 1] += smile * -0.00275
    delta_new[0, 3, 1] += smile * -0.0035
    delta_new[0, 7, 1] += smile * -0.0035

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_wink(wink, delta_new, **kwargs):
    delta_new[0, 11, 1] += wink * 0.001
    delta_new[0, 13, 1] += wink * -0.0003
    delta_new[0, 17, 0] += wink * 0.0003
    delta_new[0, 17, 1] += wink * 0.0003
    delta_new[0, 3, 1] += wink * -0.0003

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_eyebrow(eyebrow, delta_new, **kwargs):
    if eyebrow > 0:
        delta_new[0, 1, 1] += eyebrow * 0.001
        delta_new[0, 2, 1] += eyebrow * -0.001
    else:
        delta_new[0, 1, 0] += eyebrow * -0.001
        delta_new[0, 2, 0] += eyebrow * 0.001
        delta_new[0, 1, 1] += eyebrow * 0.0003
        delta_new[0, 2, 1] += eyebrow * -0.0003

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_lip_variation_zero(lip_variation_zero, delta_new, **kwargs):
    delta_new[0, 19, 0] += lip_variation_zero

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_lip_variation_one(lip_variation_one, delta_new, **kwargs):
    delta_new[0, 14, 1] += lip_variation_one * 0.001
    delta_new[0, 3, 1] += lip_variation_one * -0.0005
    delta_new[0, 7, 1] += lip_variation_one * -0.0005
    delta_new[0, 17, 2] += lip_variation_one * -0.0005

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_lip_variation_two(lip_variation_two, delta_new, **kwargs):
    delta_new[0, 20, 2] += lip_variation_two * -0.001
    delta_new[0, 20, 1] += lip_variation_two * -0.001
    delta_new[0, 14, 1] += lip_variation_two * -0.001

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_lip_variation_three(lip_variation_three, delta_new, **kwargs):
    delta_new[0, 19, 1] += lip_variation_three * 0.001
    delta_new[0, 19, 2] += lip_variation_three * 0.0001
    delta_new[0, 17, 1] += lip_variation_three * -0.0001

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_mov_x(mov_x, delta_new, **kwargs):
    delta_new[0, 5, 0] += mov_x

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_mov_y(mov_y, delta_new, **kwargs):
    delta_new[0, 5, 1] += mov_y

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/live_portrait_wrapper.py
def calc_combined_eye_ratio(c_d_eyes_i, source_lmk, device="cuda"):
    """
    FIX: Averages the driving eye ratios to prevent left-eye dominance bias.
    Ensures symmetric baseline retargeting for the LivePortrait generator.
    """
    c_s_eyes = calc_eye_close_ratio(source_lmk[None])
    c_s_eyes_tensor = torch.from_numpy(c_s_eyes).float().to(device)

    # Safely extract left and right eye ratios
    left_eye_ratio = c_d_eyes_i[0][0]
    right_eye_ratio = c_d_eyes_i[0][1] if len(c_d_eyes_i[0]) > 1 else left_eye_ratio

    # Calculate the mean to harmonize the retargeting delta
    mean_eye_ratio = (left_eye_ratio + right_eye_ratio) / 2.0

    c_d_eyes_i_numpy_m = np.array([mean_eye_ratio], dtype=np.float32)

    # Minimum 0.08 clamp to prevent eyelid mesh overlapping (Z-fighting)
    c_d_eyes_i_numpy = np.array([max(c_d_eyes_i_numpy_m[0], 0.08)], dtype=np.float32)
    c_d_eyes_i_tensor = torch.from_numpy(c_d_eyes_i_numpy).reshape(1, 1).to(device)

    # Format: [c_s,eyes, c_d,eyes,i]
    combined_eye_ratio_tensor = torch.cat([c_s_eyes_tensor, c_d_eyes_i_tensor], dim=1)

    return combined_eye_ratio_tensor


def calc_combined_eye_ratio_norm(c_d_eyes_i, source_lmk, device="cuda"):
    """Like ``calc_combined_eye_ratio``, but driven by the most closed eye."""
    c_s_eyes = calc_eye_close_ratio(source_lmk[None])
    c_s_eyes_tensor = torch.from_numpy(c_s_eyes).float().to(device)

    # Minimum 0.08 clamp to prevent eyelid mesh overlapping (Z-fighting)
    target_ratio = max(min(float(c_d_eyes_i[0][0]), float(c_d_eyes_i[0][1])), 0.08)
    target_tensor = torch.tensor(
        [[target_ratio]], dtype=torch.float32, device=c_s_eyes_tensor.device
    )

    # Format: [c_s,eyes, c_d,eyes,i]
    return torch.cat([c_s_eyes_tensor, target_tensor], dim=1)


def calc_independent_eye_ratios(
    c_d_eyes_i: np.ndarray, source_lmk: np.ndarray, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculates separate retargeting tensors for Left and Right eyes.
    Enables the 'Split-Eye' asymmetric blink (winking) trick.
    """
    c_s_eyes = calc_eye_close_ratio(source_lmk[None])
    c_s_eyes_tensor = torch.from_numpy(c_s_eyes).float().to(device)

    # Safely extract left and right eye ratios
    left_eye_ratio = float(c_d_eyes_i[0][0])
    right_eye_ratio = (
        float(c_d_eyes_i[0][1]) if len(c_d_eyes_i[0]) > 1 else left_eye_ratio
    )

    # Clamp to 0.08 minimum to avoid 3D mesh overlap (Z-fighting on eyelids)
    left_val = np.array([max(left_eye_ratio, 0.08)], dtype=np.float32)
    right_val = np.array([max(right_eye_ratio, 0.08)], dtype=np.float32)

    left_tensor = torch.from_numpy(left_val).reshape(1, 1).to(device)
    right_tensor = torch.from_numpy(right_val).reshape(1, 1).to(device)

    # Format: [c_s_left, c_s_right, target_specific_eye]
    ratio_left_target = torch.cat([c_s_eyes_tensor, left_tensor], dim=1)
    ratio_right_target = torch.cat([c_s_eyes_tensor, right_tensor], dim=1)

    return ratio_left_target, ratio_right_target


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/live_portrait_wrapper.py
def calc_combined_lip_ratio(c_d_lip_i, source_lmk, device="cuda"):
    c_s_lip = calc_lip_close_ratio(source_lmk[None])
    c_s_lip_tensor = torch.from_numpy(c_s_lip).float().to(device)
    # c_d_lip_i_tensor = torch.Tensor([c_d_lip_i[0]]).to(device).reshape(1, 1) # 1x1
    c_d_lip_i_numpy = np.array(
        [c_d_lip_i[0]], dtype=np.float32
    )  # Assicurati che sia un array NumPy
    c_d_lip_i_tensor = torch.from_numpy(c_d_lip_i_numpy).to(device).reshape(1, 1)  # 1x1
    # [c_s,lip, c_d,lip,i]
    combined_lip_ratio_tensor = torch.cat(
        [c_s_lip_tensor, c_d_lip_i_tensor], dim=1
    )  # 1x2

    return combined_lip_ratio_tensor


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/helper.py
def concat_feat(kp_source: torch.Tensor, kp_driving: torch.Tensor) -> torch.Tensor:
    """
    kp_source: (bs, k, 3)
    kp_driving: (bs, k, 3)
    Return: (bs, 2k*3)
    """
    bs_src = kp_source.shape[0]
    bs_dri = kp_driving.shape[0]
    assert bs_src == bs_dri, "batch size must be equal"

    feat = torch.cat([kp_source.view(bs_src, -1), kp_driving.view(bs_dri, -1)], dim=1)
    return feat


def apply_laplace_filter(img):
    # Definiere den Laplace-Kernel
    laplace_kernel = (
        torch.tensor(
            [[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=img.device
        )
        .unsqueeze(0)
        .unsqueeze(0)
    )

    # Erweitere den Graustufen-Bild-Tensor für Faltung (Batches und Kanäle hinzufügen)
    img = img.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W) für die Faltung
    # Faltung mit dem Laplace-Kernel durchführen
    laplacian = torch.nn.functional.conv2d(img, laplace_kernel, padding=1)

    return laplacian.squeeze(0).squeeze(0)  # (H, W)


def _map_jpeg_quality(
    base_q: int,
    face_scale: float,
    *,
    gamma: float = 0.6,
    strength: float = 1.0,
    q_min: int = 5,
    q_max: int = 95,
) -> int:
    """
    base_q:  UI-Wert [1..100]
    face_scale: tform.scale = (Original-Gesichtsbreite)/512
                <1 -> Gesicht war kleiner (upsampled); >1 -> größer (downsampled)
    gamma:    Krümmung (0.4..0.8 fühlt sich gut an)
    strength: 0..1, wie stark die Skalierung vom base_q abweicht
    q_min/q_max: harte Klammern (vermeidet Extremwerte)
    """
    # numerisch stabil klammern
    f = max(0.25, min(4.0, float(face_scale)))  # weicher Arbeitsbereich
    # norm >1, wenn f<1; norm <1, wenn f>1
    norm = (1.0 / f) ** gamma

    # weiche Mischung: bei strength=0 → base_q, bei 1 → volle Skalierung
    q_scaled = base_q * norm
    q_eff = (1.0 - strength) * base_q + strength * q_scaled

    # sauber runden + clampen
    q_eff = int(round(max(q_min, min(q_max, q_eff))))
    return q_eff


def jpegBlur(img: torch.Tensor, q: int) -> torch.Tensor:
    """
    img: [3,H,W], float32 (0..255) ODER (0..1) ODER uint8 (0..255)
    q:   1..100
    """
    if img.ndim != 3 or img.shape[0] != 3:
        raise ValueError("Image must have shape [3,H,W].")
    device = img.device

    # in uint8 konvertieren (sauber klammern + runden)
    if img.dtype == torch.float32 or img.dtype == torch.float64:
        # Erkennen, ob 0..1 -> auf 0..255 hochskalieren
        mx = float(img.max().detach().item())
        if mx <= 1.0 + 1e-6:
            img_uint8 = (img.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu()
        else:
            img_uint8 = img.clamp(0, 255).round().to(torch.uint8).cpu()
    elif img.dtype == torch.uint8:
        img_uint8 = img.cpu()
    else:
        img_uint8 = img.to(torch.float32).clamp(0, 255).round().to(torch.uint8).cpu()

    # Encoding erwartet [H,W,C] auf CPU
    img_hwc = img_uint8.contiguous()  # .permute(1, 2, 0).contiguous()
    buf = torchvision.io.encode_jpeg(img_hwc, quality=int(q))
    out_hwc = torchvision.io.decode_jpeg(buf)  # [H,W,C], uint8
    out_chw = out_hwc  # .permute(2, 0, 1).contiguous()       # [3,H,W]

    return out_chw.to(device=device, dtype=torch.float32)


def _smoothed_cdf(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Smoothed, non-decreasing 256-bin CDF per channel of ``values`` ([C, N] in 0..1)."""
    bins = (values * 256.0).long().clamp_(0, 255)
    hist = torch.zeros(values.shape[0], 256, device=values.device)
    hist = hist.scatter_add_(1, bins, weights) + 1e-6
    cdf = torch.cumsum(hist / hist.sum(1, keepdim=True), dim=1).cummax(1)[0]
    padded = torch.nn.functional.pad(cdf, (1, 1))
    return (0.5 * (padded[:, :-2] + padded[:, 2:])).cummax(1)[0]


def _match_histograms(
    source_image: torch.Tensor,
    target_image: torch.Tensor,
    diffslider: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Match ``target_image`` to the per-channel histograms of ``source_image`` (0..255 CHW).

    All channels run together and nothing is read back to the CPU: boolean indexing,
    NaN filtering and asserts forced a GPU sync per channel and dominated the cost.
    """
    source = source_image.float() / 255.0
    target = target_image.float() / 255.0

    # Exclude pure-black padding independently so asymmetric pads do not skew CDFs.
    source_valid = source.sum(dim=0) > 0.01
    target_valid = target.sum(dim=0) > 0.01
    if mask is not None:
        mask = mask.bool()
        if mask.dim() == 3 and mask.size(0) == 1:
            mask = mask.squeeze(0)
        source_valid = source_valid & mask
        target_valid = target_valid & mask
    # Without reference or target pixels there is nothing to match.
    target_valid = target_valid & source_valid.any()

    def flat(image: torch.Tensor, valid: torch.Tensor):
        weights = (torch.isfinite(image) & valid).float().flatten(1)
        values = torch.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
        return values.clamp(0.0, 1.0).flatten(1), weights

    target_values, target_weights = flat(target, target_valid)
    source_values, source_weights = flat(source, source_valid)
    source_cdf = _smoothed_cdf(source_values, source_weights)
    target_cdf = _smoothed_cdf(target_values, target_weights)

    # Target value -> CDF. Bins are uniform, so the bin index is the value itself.
    pos = target_values.clamp(max=255.0 / 256.0) * 256.0
    idx = pos.long().clamp_(0, 254)
    low = target_cdf.gather(1, idx)
    level = low + (target_cdf.gather(1, idx + 1) - low) * (pos - idx)
    level = torch.maximum(level, source_cdf[:, :1])
    level = torch.minimum(level, source_cdf[:, -1:]).contiguous()

    # CDF -> source value (inverse lookup).
    idx = (torch.searchsorted(source_cdf, level, right=True) - 1).clamp_(0, 254)
    low = source_cdf.gather(1, idx)
    step = source_cdf.gather(1, idx + 1) - low
    step = torch.where(step == 0, 1e-6, step)
    matched = (idx + (level - low) / step) / 256.0

    # The CDF is flat outside the source range, so rounding there could throw a few
    # pixels far beyond it (bright or dark specks).
    used = source_weights > 0
    source_min = torch.where(used, source_values, 1.0).amin(1, keepdim=True)
    source_max = torch.where(used, source_values, 0.0).amax(1, keepdim=True)
    matched = torch.minimum(torch.maximum(matched, source_min), source_max)

    # Padding and unmasked pixels stay as they were.
    matched = torch.where(target_valid, matched.view_as(target), target)
    alpha = diffslider / 100.0
    return ((1 - alpha) * target + alpha * matched).mul(255.0).clamp(0.0, 255.0)


def histogram_matching(source_image, target_image, diffslider):
    return _match_histograms(source_image, target_image, diffslider)


def histogram_matching_withmask(source_image, target_image, mask, diffslider):
    return _match_histograms(source_image, target_image, diffslider, mask)


def histogram_matching_DFL_test(source_image, target_image, diffslider):
    """
    IMPROVED 'Smart Context' Color Transfer.
    Captures the global atmosphere (Skin + Background/Hair) like original DFL_Test,
    BUT excludes pure black padding (0,0,0) to prevent artificial darkening/greying.
    This gives better contrast/blending on edges than DFL_Orig.
    """

    # 1. Prepare Data
    s_img = source_image.float() / 255.0
    t_img = target_image.float() / 255.0

    # 2. Smart Context Mask: Select pixels that are NOT pure black (padding)
    # We sum the channels: if R+G+B > 0, it's a valid pixel.
    s_mask = s_img.sum(dim=0) > 0.0  # [H, W]
    t_mask = t_img.sum(dim=0) > 0.0

    # Fallback: if image is fully black (rare error), use whole image
    if s_mask.sum() == 0:
        s_mask = torch.ones_like(s_mask)
    if t_mask.sum() == 0:
        t_mask = torch.ones_like(t_mask)

    # 3. Convert to LAB
    s_lab = rgb_to_lab(s_img, normalize=False)
    t_lab = rgb_to_lab(t_img, normalize=False)

    # 4. Calculate Stats on NON-PADDING pixels only
    # Flatten spatial dims and mask
    s_vals = s_lab[:, s_mask]  # [3, N_pixels]
    t_vals = t_lab[:, t_mask]

    s_mean = s_vals.mean(dim=1).view(3, 1, 1)
    s_std = s_vals.std(dim=1).view(3, 1, 1)

    t_mean = t_vals.mean(dim=1).view(3, 1, 1)
    t_std = t_vals.std(dim=1).view(3, 1, 1)

    t_std += 1e-6

    # 5. Apply Reinhard Transfer
    t_lab_trans = (t_lab - t_mean) * (s_std / t_std) + s_mean

    # 6. Clamp
    t_lab_trans[0] = torch.clamp(t_lab_trans[0], 0, 100)
    t_lab_trans[1] = torch.clamp(t_lab_trans[1], -127, 127)
    t_lab_trans[2] = torch.clamp(t_lab_trans[2], -127, 127)

    # 7. Convert back
    result = lab_to_rgb(t_lab_trans, normalize=False)
    result = torch.clamp(result, 0, 1)

    # 8. Blend
    alpha = diffslider / 100.0
    final = (1 - alpha) * t_img + alpha * result

    return torch.clamp(final * 255.0, 0, 255)


def histogram_matching_DFL_Orig(source_image, target_image, mask, diffslider):
    """
    OPTIMIZED Statistical Color Transfer (Reinhard) using Mask.
    """

    # 1. Prepare Data
    s_img = source_image.float() / 255.0
    t_img = target_image.float() / 255.0

    # Ensure mask is binary and right shape
    if mask.dim() == 3 and mask.shape[0] == 1:
        mask = mask.squeeze(0)  # [H, W]

    # Exclude black background pixels from statistical calculations independently.
    s_valid = s_img.sum(dim=0) > 0.01
    t_valid = t_img.sum(dim=0) > 0.01
    s_mask = (mask > 0.05) & s_valid
    t_mask = (mask > 0.05) & t_valid

    # If mask is empty after filtering, return original
    if t_mask.sum() < 100:
        return target_image
    if s_mask.sum() == 0:
        s_mask = torch.ones_like(s_mask)

    # 2. Convert to LAB
    s_lab = rgb_to_lab(s_img, normalize=False)
    t_lab = rgb_to_lab(t_img, normalize=False)

    # 3. Calculate Stats on VALID PIXELS ONLY
    # Shape becomes [3, N_Valid_Pixels]
    s_masked = s_lab[:, s_mask]
    t_masked = t_lab[:, t_mask]

    # Calculate Mean and Std
    s_mean = s_masked.mean(dim=1).view(3, 1, 1)
    s_std = s_masked.std(dim=1).view(3, 1, 1)

    t_mean = t_masked.mean(dim=1).view(3, 1, 1)
    t_std = t_masked.std(dim=1).view(3, 1, 1)

    t_std += 1e-6  # Safety against division by zero

    # 4. Apply Transfer globally
    t_lab_trans = (t_lab - t_mean) * (s_std / t_std) + s_mean

    # 5. Clamp LAB values
    t_lab_trans[0] = torch.clamp(t_lab_trans[0], 0, 100)
    t_lab_trans[1] = torch.clamp(t_lab_trans[1], -127, 127)
    t_lab_trans[2] = torch.clamp(t_lab_trans[2], -127, 127)

    # 6. Convert back
    result = lab_to_rgb(t_lab_trans, normalize=False)
    result = torch.clamp(result, 0, 1)

    # 7. Blend
    alpha = diffslider / 100.0
    final = (1 - alpha) * t_img + alpha * result

    return torch.clamp(final * 255.0, 0, 255)


def apply_adain_color_transfer(
    source: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    blend_amount: float = 100.0,
    calc_mask: torch.Tensor = None,
) -> torch.Tensor:
    """
    Applies statistical color transfer (AdaIN) from the target to the source.
    Now operates in LAB Color Space instead of RGB.
    RGB matching crushes contrast. LAB safely separates Lightness (L) from Color (A/B).
    """
    import torch.nn.functional as F

    eps = 1e-6

    # Convert to float and normalize to [0, 1] for LAB conversion
    src_norm = source.float() / 255.0
    tgt_norm = target.float() / 255.0

    # Format blending mask
    if mask.dtype == torch.bool:
        mask = mask.float()
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)

    # 1. PREPARE THE CALCULATION MASK (Statistics Core)
    if calc_mask is None:
        # Auto-generate a safe core mask by heavily eroding the soft mask
        core_mask = -F.max_pool2d(
            -mask.unsqueeze(0), kernel_size=31, stride=1, padding=15
        ).squeeze(0)

        calc_mask_ready = (core_mask > 0.8).float()

        # Failsafe if erosion destroyed the mask
        if torch.sum(calc_mask_ready) < 100:
            calc_mask_ready = mask
    else:
        calc_mask_ready = (
            calc_mask.float() if calc_mask.dtype == torch.bool else calc_mask
        )
        if calc_mask_ready.dim() == 2:
            calc_mask_ready = calc_mask_ready.unsqueeze(0)

    # Filter out black padding pixels independently for source/target stats.
    s_non_black = (src_norm.sum(dim=0, keepdim=True) > 0.01).float()
    t_non_black = (tgt_norm.sum(dim=0, keepdim=True) > 0.01).float()

    s_calc_mask = calc_mask_ready * s_non_black
    t_calc_mask = calc_mask_ready * t_non_black

    s_calc_mask_sum = torch.sum(s_calc_mask, dim=(1, 2), keepdim=True) + eps
    t_calc_mask_sum = torch.sum(t_calc_mask, dim=(1, 2), keepdim=True) + eps

    # 2. CONVERT TO LAB SPACE
    src_lab = rgb_to_lab(src_norm, normalize=False)
    tgt_lab = rgb_to_lab(tgt_norm, normalize=False)

    # 3. Compute Means and Variances on LAB channels strictly inside the core mask
    src_mean = (
        torch.sum(src_lab * s_calc_mask, dim=(1, 2), keepdim=True) / s_calc_mask_sum
    )
    tgt_mean = (
        torch.sum(tgt_lab * t_calc_mask, dim=(1, 2), keepdim=True) / t_calc_mask_sum
    )

    src_var = (
        torch.sum(s_calc_mask * (src_lab - src_mean) ** 2, dim=(1, 2), keepdim=True)
        / s_calc_mask_sum
    )
    tgt_var = (
        torch.sum(t_calc_mask * (tgt_lab - tgt_mean) ** 2, dim=(1, 2), keepdim=True)
        / t_calc_mask_sum
    )

    src_std = torch.sqrt(src_var + eps)
    tgt_std = torch.sqrt(tgt_var + eps)

    # 4. Apply AdaIN transformation globally in LAB space
    src_matched_lab = ((src_lab - src_mean) / src_std) * tgt_std + tgt_mean

    # Clamp LAB values to valid biological/visual ranges to prevent artifacts
    src_matched_lab[0] = torch.clamp(src_matched_lab[0], 0, 100)  # L (Lightness)
    src_matched_lab[1] = torch.clamp(src_matched_lab[1], -127, 127)  # A (Red/Green)
    src_matched_lab[2] = torch.clamp(src_matched_lab[2], -127, 127)  # B (Blue/Yellow)

    # 5. Convert back to RGB and scale back to [0, 255]
    src_matched_rgb = lab_to_rgb(src_matched_lab, normalize=False) * 255.0
    src_matched_rgb = torch.clamp(src_matched_rgb, 0.0, 255.0)

    # 6. Blend based on user amount and the SOFT APPLICATION MASK
    alpha = blend_amount / 100.0
    result = (src_matched_rgb * mask * alpha) + (
        source.float() * (1.0 - (mask * alpha))
    )

    return torch.clamp(result, 0.0, 255.0)


def transform_t(img, center, output_size, scale, rotation):
    device = img.device
    dtype = img.dtype
    img = pad_image_by_size(img, output_size)

    scale_ratio = scale
    rot_rad = torch.tensor(rotation * torch.pi / 180.0, device=device, dtype=dtype)
    cos_theta = torch.cos(rot_rad) * scale_ratio
    sin_theta = torch.sin(rot_rad) * scale_ratio

    a = cos_theta
    b = sin_theta
    c = -sin_theta
    d = cos_theta

    cx, cy = center
    cx = cx * scale_ratio
    cy = cy * scale_ratio
    tx = -cx
    ty = -cy
    tx_final = output_size / 2
    ty_final = output_size / 2
    tx_total = tx_final + a * tx + b * ty
    ty_total = ty_final + c * tx + d * ty

    M = torch.tensor([[a, b, tx_total], [c, d, ty_total]], dtype=dtype, device=device)
    img_batch = img.unsqueeze(0)
    grid = torch.nn.functional.affine_grid(
        M.unsqueeze(0), img_batch.size(), align_corners=False
    )
    cropped_batch = torch.nn.functional.grid_sample(
        img_batch, grid, align_corners=False, mode="bilinear"
    )
    cropped = cropped_batch.squeeze(0)

    return cropped, M


def trans_points2d_t(pts, M):
    if pts.dim() != 2 or pts.size(1) != 2:
        raise ValueError("pts deve essere un tensore 2D con dimensione (N, 2)")
    ones_column = torch.ones((pts.size(0), 1), dtype=pts.dtype, device=pts.device)
    homogeneous_pts = torch.cat([pts, ones_column], dim=1)
    transformed_pts = homogeneous_pts @ M.T

    return transformed_pts[:, :2]


def invertAffineTransform_t(M):
    if M.dim() == 2 and M.size() == (2, 3):
        M_H = torch.cat(
            [M, torch.tensor([[0, 0, 1]], device=M.device, dtype=M.dtype)], dim=0
        )
        IM_H = torch.inverse(M_H)
        IM = IM_H[:2, :]
    else:
        raise ValueError("M deve essere di dimensione (2, 3)")

    return IM


def get_face_orientation_t(face_size, lmk):
    global arcface_src_cuda
    assert lmk.shape == (5, 2), "lmk deve essere un tensore di forma (5, 2)"
    device = lmk.device

    # Aggiungiamo un controllo per portare arcface_src_cuda su CUDA se necessario
    if device != arcface_src_cuda.device:
        arcface_src_cuda = arcface_src_cuda.to(device)

    # Non è necessario ripetere per batch perché `lmk` ha già forma (5, 2)
    src_scaled = (face_size / 112.0) * arcface_src_cuda  # Shape: (5, 2)

    # Calcolo del centro dei landmark
    centroid_lmk = lmk.mean(dim=0, keepdim=True)  # Shape: (1, 2)
    centroid_src = src_scaled.mean(dim=0, keepdim=True)  # Shape: (1, 2)

    # Landmark centrati
    lmk_centered = lmk - centroid_lmk  # Shape: (5, 2)
    src_centered = src_scaled - centroid_src  # Shape: (5, 2)

    # Norme
    norm_lmk = torch.norm(lmk_centered, dim=1).pow(2).sum().unsqueeze(0)  # Shape: (1,)
    norm_src = torch.norm(src_centered, dim=1).pow(2).sum().unsqueeze(0)  # Shape: (1,)
    scale = torch.sqrt(norm_src / norm_lmk)  # Shape: (1,)

    # Scaling dei landmark
    lmk_scaled = lmk_centered * scale  # Shape: (5, 2)

    # Calcolo della matrice di covarianza
    covariance = torch.mm(src_centered.t(), lmk_scaled)  # Shape: (2, 2)
    U, S, V = torch.svd(covariance)

    # Calcolo della matrice di rotazione
    R = torch.mm(U, V.t())  # Shape: (2, 2)

    # Controllo del determinante per garantire una rotazione valida
    det = torch.det(R)
    if det < 0:
        U[:, -1] *= -1
        R = torch.mm(U, V.t())

    # Calcolo dell'angolo in radianti e conversione in gradi
    angle_rad = torch.atan2(R[1, 0], R[0, 0])  # Forma (1,)
    angle_deg = torch.rad2deg(angle_rad)

    return angle_deg


def calculate_lmk_rotation_translation(source_landmarks, target_landmarks):
    """
    Calcola la matrice di rotazione e traslazione tra due insiemi di punti di landmark.

    :param source_landmarks: numpy array di dimensione (203, 2) o (203, 3) - Landmark sorgente.
    :param target_landmarks: numpy array di dimensione (203, 2) o (203, 3) - Landmark target.
    :return: (R, t) - Matrice di rotazione e vettore di traslazione.
    """

    # Step 1: Calcola i centri di massa di ciascun insieme di punti
    source_center = np.mean(source_landmarks, axis=0)
    target_center = np.mean(target_landmarks, axis=0)

    # Step 2: Centra i punti rispetto al centro di massa
    centered_source = source_landmarks - source_center
    centered_target = target_landmarks - target_center

    # Step 3: Calcola la matrice di covarianza
    covariance_matrix = np.dot(centered_source.T, centered_target)

    # Step 4: Applica la decomposizione SVD
    U, S, Vt = np.linalg.svd(covariance_matrix)

    # Step 5: Calcola la matrice di rotazione
    R = np.dot(Vt.T, U.T)

    # Step 6: Correggi eventuali riflessioni (per mantenere la det(R) = 1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = np.dot(Vt.T, U.T)

    # Step 7: Calcola la traslazione
    t = target_center - np.dot(source_center, R)

    return R, t


def rotation_matrix_to_angle(R):
    """
    Converti la matrice di rotazione 2x2 in un angolo (in gradi).
    """
    # Calcola l'angolo di rotazione in radianti
    angle_rad = np.arctan2(R[1, 0], R[0, 0])  # Usando la matrice di rotazione
    # Converti l'angolo in gradi
    angle_deg = np.degrees(angle_rad)

    return angle_deg


def get_matrix_lmk_rotation_translation(R, t):
    """
    Combina la matrice di rotazione e il vettore di traslazione in un'istanza SimilarityTransform.

    :param R: Matrice di rotazione 2x2.
    :param t: Vettore di traslazione 2x1.
    :return: Istanza di SimilarityTransform con rotazione e traslazione.
    """
    # Estrai l'angolo di rotazione dalla matrice di rotazione
    rotation_angle = rotation_matrix_to_angle(R)

    # Crea un'istanza di SimilarityTransform usando l'angolo di rotazione e la traslazione
    t = trans.SimilarityTransform(rotation=np.radians(rotation_angle), translation=t)

    M = t.params[0:2]

    return M


def calc_face_yaw_pitch(kps):
    """
    Estimates the Yaw (Left/Right) and Pitch (Up/Down) angles based on 5 landmarks.
    Returns values roughly in degrees.
    """
    # kps order: 0:Left Eye, 1:Right Eye, 2:Nose, 3:Left Mouth, 4:Right Mouth
    le = kps[0]
    re = kps[1]
    n = kps[2]
    lm = kps[3]
    rm = kps[4]

    # --- YAW CALCULATION (Left - Right) ---
    # Compare distance from Nose to Left Eye vs Nose to Right Eye
    # We use horizontal distances (x-coordinates)
    dist_n_le = n[0] - le[0]
    dist_re_n = re[0] - n[0]

    # Avoid division by zero
    diff = dist_n_le - dist_re_n
    sum_dist = dist_n_le + dist_re_n + 1e-6

    # Ratio roughly between -1 and 1. Scaled to approx degrees.
    # Positive = Looking Right (User's Right, Image Left)
    # Negative = Looking Left
    yaw = (diff / sum_dist) * 90.0

    # --- PITCH CALCULATION (Up - Down) ---
    # Compare center of eyes to nose vs nose to center of mouth
    eye_center_y = (le[1] + re[1]) / 2
    mouth_center_y = (lm[1] + rm[1]) / 2

    dist_eye_nose = n[1] - eye_center_y
    dist_nose_mouth = mouth_center_y - n[1]

    # Typical ratio is around 0.8 to 1.0 for frontal
    # If eye-nose distance decreases -> Looking Up
    # If eye-nose distance increases -> Looking Down

    ratio = dist_eye_nose / (dist_nose_mouth + 1e-6)

    # Heuristic adjustment to center around 0 degrees
    # This is a rough approximation suitable for masking triggers
    pitch = (1.0 - ratio) * 90.0

    return yaw, pitch
