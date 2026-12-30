import os
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PySide6 import QtWidgets, QtGui, QtCore

import app.helpers.miscellaneous as misc_helpers

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

_PREVIEW_FPS_STALE_SEC = 1.15
# Session-average FPS ('AVG:' overlay line): ignore this many seconds after Play (buffer/preroll).
_SESSION_FPS_WARMUP_SEC = 3.0


# Maps Settings → Linear blend quality (fragment shader u_mode).
_PREVIEW_LINEAR_BLEND_SHADER_MODE: dict[str, int] = {
    "sRGB mix": 0,
    "Linear (gamma)": 1,
    "Luma-weighted": 2,
    "Edge-aware": 3,
    "Pro (linear + luma + edges)": 4,
}


def preview_linear_blend_shader_mode_int(main_window: "MainWindow") -> int:
    sel = str(
        main_window.control.get("PreviewLinearBlendShaderSelection", "sRGB mix")
    )
    return _PREVIEW_LINEAR_BLEND_SHADER_MODE.get(sel, 0)


def is_linear_preview_interpolation_method(method: object) -> bool:
    """True for linear preview (current name or legacy workspace value)."""
    v = str(method).strip()
    return v in ("Linear (GPU)", "Linear (OpenGL)", "Linear (CPU)")


def preview_opengl_surface_format() -> QtGui.QSurfaceFormat:
    """OpenGL Core profile for QOpenGLWidget (FSR / linear blend). Override with VISIOMASTER_PREVIEW_GL=major.minor (e.g. 3.3 or 4.6)."""
    raw = os.environ.get("VISIOMASTER_PREVIEW_GL", "").strip()
    major, minor = 4, 5
    if raw:
        try:
            if "." in raw:
                a, b = raw.split(".", 1)
                major, minor = max(3, int(a)), max(0, int(b))
            else:
                v = int(raw)
                if v >= 40:
                    major, minor = v // 10, v % 10
                elif v == 33:
                    major, minor = 3, 3
        except ValueError:
            pass
    fmt = QtGui.QSurfaceFormat()
    fmt.setRenderableType(QtGui.QSurfaceFormat.RenderableType.OpenGL)
    fmt.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setMajorVersion(int(major))
    fmt.setMinorVersion(int(minor))
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    fmt.setSwapBehavior(QtGui.QSurfaceFormat.SwapBehavior.DoubleBuffer)
    # KHR_debug: véase VISIOMASTER_GL_DEBUG / GL_DEBUG_NOTIFICATIONS / GL_DEBUG_SYNC en video_preview_fsr_gl_item
    raw_dbg = os.environ.get("VISIOMASTER_GL_DEBUG", "").strip().lower()
    if raw_dbg in ("1", "true", "yes", "on", "all"):
        try:
            fmt.setOption(QtGui.QSurfaceFormat.FormatOption.DebugContext)
        except Exception:
            pass
    return fmt


def resolve_qgraphics_gl_viewport_widget(
    painter: QtGui.QPainter,
    widget: QtWidgets.QWidget | None,
    scene: QtWidgets.QGraphicsScene | None,
) -> QtWidgets.QWidget | None:
    """Return the QOpenGLWidget used as viewport; paint() often gets widget=None with GL viewport."""
    try:
        from PySide6.QtOpenGLWidgets import QOpenGLWidget
    except ImportError:
        return None
    if isinstance(widget, QOpenGLWidget):
        return widget
    dev = painter.device()
    if isinstance(dev, QOpenGLWidget):
        return dev
    if scene is not None:
        for view in scene.views():
            vp = view.viewport()
            if isinstance(vp, QOpenGLWidget):
                return vp
    return None


def _ensure_graphics_view_full_viewport_updates_for_gl(main_window: "MainWindow") -> None:
    """Minimal/Smart viewport updates often skip repainting QGraphicsItem + native GL (FSR/blend)."""
    gv = main_window.graphicsViewFrame
    if getattr(gv, "_visomaster_gl_full_viewport", False):
        return
    gv.setViewportUpdateMode(
        QtWidgets.QGraphicsView.ViewportUpdateMode.FullViewportUpdate
    )
    setattr(gv, "_visomaster_gl_full_viewport", True)


def ensure_preview_graphics_view_subclass(main_window: "MainWindow") -> None:
    """Replace the designer QGraphicsView with VisoMasterPreviewGraphicsView."""
    from app.ui.widgets.preview_graphics_view import VisoMasterPreviewGraphicsView

    old = main_window.graphicsViewFrame
    if isinstance(old, VisoMasterPreviewGraphicsView):
        return
    parent = old.parent()
    lay = parent.layout() if parent is not None else None
    new = VisoMasterPreviewGraphicsView(parent)
    new._visomaster_main_window = main_window  # FSR overlay after paintEvent (see composite_fsr_*)
    new.setObjectName(old.objectName())
    new.setGeometry(old.geometry())
    new.setSizePolicy(old.sizePolicy())
    new.setMinimumSize(old.minimumSize())
    new.setMaximumSize(old.maximumSize())
    new.setMouseTracking(old.hasMouseTracking())
    new.setFrameShape(old.frameShape())
    new.setFrameShadow(old.frameShadow())
    new.setLineWidth(old.lineWidth())
    new.setMidLineWidth(old.midLineWidth())
    if lay is not None:
        lay.replaceWidget(old, new)
    old.deleteLater()
    main_window.graphicsViewFrame = new


def _restore_graphics_view_viewport_update_mode(main_window: "MainWindow") -> None:
    gv = main_window.graphicsViewFrame
    if not getattr(gv, "_visomaster_gl_full_viewport", False):
        return
    gv.setViewportUpdateMode(
        QtWidgets.QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate
    )
    setattr(gv, "_visomaster_gl_full_viewport", False)


def ensure_video_preview_opengl_viewport(main_window: "MainWindow") -> bool:
    """
    Switch QGraphicsView to an OpenGL viewport once (for shader-based linear preview).
    Returns False if QtOpenGLWidgets is unavailable or setViewport fails.
    """
    if getattr(main_window, "_video_preview_opengl_viewport_active", False):
        try:
            from PySide6.QtOpenGLWidgets import QOpenGLWidget

            try:
                from app.ui.widgets.preview_opengl_viewport_widget import (
                    VisoMasterPreviewOpenGLViewport,
                )
            except ImportError:
                VisoMasterPreviewOpenGLViewport = None  # type: ignore[misc, assignment]

            vport = main_window.graphicsViewFrame.viewport()
            if (
                VisoMasterPreviewOpenGLViewport is not None
                and isinstance(vport, QOpenGLWidget)
                and not isinstance(vport, VisoMasterPreviewOpenGLViewport)
            ):
                fmt = vport.format()
                ub = vport.updateBehavior()
                new_vp = VisoMasterPreviewOpenGLViewport(main_window)
                new_vp.setFormat(fmt)
                new_vp.setUpdateBehavior(ub)
                main_window.graphicsViewFrame.setViewport(new_vp)
                for attr in (
                    "_video_preview_blend_gl_item",
                    "_video_preview_fsr_gl_item",
                    "_video_preview_nis_gl_item",
                ):
                    it = getattr(main_window, attr, None)
                    if it is not None:
                        try:
                            it.reset_gl_state()
                        except Exception:
                            pass
                vport = new_vp
            if isinstance(vport, QOpenGLWidget) and not getattr(
                vport, "_visomaster_no_partial_done", False
            ):
                vport.setUpdateBehavior(QOpenGLWidget.UpdateBehavior.NoPartialUpdate)
                setattr(vport, "_visomaster_no_partial_done", True)
        except Exception:
            pass
        _ensure_graphics_view_full_viewport_updates_for_gl(main_window)
        return True
    try:
        from PySide6.QtOpenGLWidgets import QOpenGLWidget
    except ImportError:
        print(
            "[WARN] Linear preview: PySide6.QtOpenGLWidgets not available; "
            "falling back to NumPy blend for interpolation ticks."
        )
        setattr(main_window, "_video_preview_opengl_viewport_failed", True)
        return False
    try:
        try:
            from app.ui.widgets.preview_opengl_viewport_widget import (
                VisoMasterPreviewOpenGLViewport,
            )
        except ImportError:
            VisoMasterPreviewOpenGLViewport = None  # type: ignore[misc, assignment]
        if VisoMasterPreviewOpenGLViewport is not None:
            gl_vp = VisoMasterPreviewOpenGLViewport(main_window)
        else:
            gl_vp = QOpenGLWidget()
        gl_vp.setFormat(preview_opengl_surface_format())
        # PartialUpdate (default) can coalesce rapid repaints → ~half the visible refresh rate
        # (e.g. 30 logical updates / 15 compositor presents). Decoupled presenter needs each tick.
        gl_vp.setUpdateBehavior(QOpenGLWidget.UpdateBehavior.NoPartialUpdate)
        main_window.graphicsViewFrame.setViewport(gl_vp)
        main_window._video_preview_opengl_viewport_active = True
        main_window._video_preview_opengl_viewport_failed = False
        _ensure_graphics_view_full_viewport_updates_for_gl(main_window)
        return True
    except Exception as e:
        print(f"[WARN] Linear preview GPU: could not enable OpenGL viewport: {e}")
        main_window._video_preview_opengl_viewport_failed = True
        return False


def restore_video_preview_raster_viewport(main_window: "MainWindow") -> None:
    """Revert QGraphicsView to raster when no OpenGL preview path is still required."""
    if not preview_linear_gpu_display_enabled(main_window):
        blend_item = getattr(main_window, "_video_preview_blend_gl_item", None)
        if blend_item is not None:
            try:
                blend_item.setVisible(False)
                blend_item.reset_gl_state()
            except RuntimeError:
                invalidate_video_preview_blend_gl_item_ref(main_window)
    if not preview_fsr1_gpu_display_enabled(main_window):
        fsr_item = getattr(main_window, "_video_preview_fsr_gl_item", None)
        if fsr_item is not None:
            try:
                fsr_item.setVisible(False)
                fsr_item.reset_gl_state()
            except RuntimeError:
                invalidate_video_preview_blend_gl_item_ref(main_window)
    if not preview_nis_gpu_display_enabled(main_window):
        nis_item = getattr(main_window, "_video_preview_nis_gl_item", None)
        if nis_item is not None:
            try:
                nis_item.setVisible(False)
                nis_item.reset_gl_state()
            except RuntimeError:
                invalidate_video_preview_blend_gl_item_ref(main_window)

    if preview_linear_gpu_display_enabled(main_window) or preview_fsr1_gpu_display_enabled(
        main_window
    ) or preview_nis_gpu_display_enabled(main_window):
        ensure_video_preview_opengl_viewport(main_window)
        return

    if not getattr(main_window, "_video_preview_opengl_viewport_active", False):
        return
    try:
        main_window.graphicsViewFrame.setViewport(QtWidgets.QWidget())
    except Exception as e:
        print(f"[WARN] Could not restore raster preview viewport: {e}")
    main_window._video_preview_opengl_viewport_active = False
    _restore_graphics_view_viewport_update_mode(main_window)


def preview_linear_gpu_display_enabled(main_window: "MainWindow") -> bool:
    """Linear interpolation uses OpenGL in the main video preview (no separate CPU/GPU toggle)."""
    if main_window.video_processor.file_type != "video":
        return False
    if not main_window.control.get("PreviewFrameGenEnableToggle", False):
        return False
    m = main_window.control.get("FrameInterpolationMethodSelection", "Linear (GPU)")
    if not is_linear_preview_interpolation_method(m):
        return False
    if main_window.control.get("SendVirtCamFramesEnableToggle", False):
        return False
    return True


def preview_fsr1_gpu_display_enabled(main_window: "MainWindow") -> bool:
    """FSR 1 (EASU+RCAS) preview upscale/sharpen; exclusive with linear GPU blend path."""
    if main_window.video_processor.file_type != "video":
        return False
    if not main_window.control.get("PreviewFsr1EnableToggle", False):
        return False
    if main_window.control.get("SendVirtCamFramesEnableToggle", False):
        return False
    if preview_linear_gpu_display_enabled(main_window):
        return False
    return True


def preview_nis_gpu_display_enabled_with_toggle(
    main_window: "MainWindow", preview_nis_on: bool
) -> bool:
    """Misma lógica que la ruta GPU NIS, usando *preview_nis_on* en lugar del control (p. ej. antes de update_control)."""
    if main_window.video_processor.file_type != "video":
        return False
    if not preview_nis_on:
        return False
    if main_window.control.get("SendVirtCamFramesEnableToggle", False):
        return False
    if preview_linear_gpu_display_enabled(main_window):
        return False
    if main_window.control.get("PreviewFsr1EnableToggle", False):
        return False
    return True


def preview_nis_gpu_display_enabled(main_window: "MainWindow") -> bool:
    """NVIDIA Image Scaling (NVScaler) preview; exclusive with FSR1 and linear GPU blend."""
    return preview_nis_gpu_display_enabled_with_toggle(
        main_window,
        bool(main_window.control.get("PreviewNisEnableToggle", False)),
    )


def preview_gl_spatial_upscale_preview_enabled(main_window: "MainWindow") -> bool:
    """True if FSR1 or NIS preview upscale path should receive BGR frames."""
    return preview_fsr1_gpu_display_enabled(main_window) or preview_nis_gpu_display_enabled(
        main_window
    )


def preview_fsr1_sharpness(main_window: "MainWindow") -> float:
    raw = main_window.control.get("PreviewFsr1SharpnessDecimalSlider", "0.35")
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return 0.35


def preview_fsr1_pipeline_shaders_enabled(main_window: "MainWindow") -> bool:
    """When False, FSR preview uses a simple texture blit (tests GL setup vs EASU/RCAS)."""
    return bool(main_window.control.get("PreviewFsr1ShadersEnableToggle", True))


def preview_fsr1_source_scale_percent(main_window: "MainWindow") -> float:
    """100 = textura a resolución completa; menor = downscale antes de EASU (solo preview, más upscale visible)."""
    raw = main_window.control.get("PreviewFsr1SourceScalePercentSlider", "100")
    try:
        v = float(str(raw).strip())
    except (TypeError, ValueError):
        return 100.0
    return max(25.0, min(100.0, v))


def preview_nis_sharpness_0_1(main_window: "MainWindow") -> float:
    raw = main_window.control.get("PreviewNisSharpnessDecimalSlider", "0.50")
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return 0.5


def preview_nis_compute_shaders_enabled(main_window: "MainWindow") -> bool:
    return bool(main_window.control.get("PreviewNisShadersEnableToggle", True))


def preview_nis_source_scale_percent(main_window: "MainWindow") -> float:
    raw = main_window.control.get("PreviewNisSourceScalePercentSlider", "100")
    try:
        v = float(str(raw).strip())
    except (TypeError, ValueError):
        return 100.0
    return max(25.0, min(100.0, v))


def preview_nis_debug_env() -> bool:
    """VISIOMASTER_DEBUG_NIS=1 (etc.): trazas [NIS] en consola (arrancar app desde terminal)."""
    v = os.environ.get("VISIOMASTER_DEBUG_NIS", "").strip().lower()
    return v in ("1", "true", "yes", "on", "all")


def preview_gl_khr_debug_env() -> bool:
    """VISIOMASTER_GL_DEBUG=1: contexto debug + callback KHR (mensajes del driver si los hay)."""
    v = os.environ.get("VISIOMASTER_GL_DEBUG", "").strip().lower()
    return v in ("1", "true", "yes", "on", "all")


def primary_preview_graphics_item_for_fit(
    main_window: "MainWindow",
) -> tuple[QtWidgets.QGraphicsItem | None, QtCore.QRectF | None]:
    """
    Item visible que define el encuadre del preview (FSR, blend GPU o pixmap).
    Evita usar el QGraphicsPixmapItem oculto durante FSR/GPU (rompe zoom y sceneRect).
    """
    scene = main_window.graphicsViewFrame.scene()
    if scene is None:
        return None, None

    def _visible_item_rect(
        it: QtWidgets.QGraphicsItem | None,
    ) -> tuple[QtWidgets.QGraphicsItem | None, QtCore.QRectF | None]:
        if it is None:
            return None, None
        try:
            if it.scene() is not scene:
                return None, None
            if not it.isVisible():
                return None, None
            return it, it.boundingRect()
        except RuntimeError:
            return None, None

    pair = _visible_item_rect(get_screenshot_overlay_item(main_window))
    if pair[0] is not None:
        return pair
    pair = _visible_item_rect(getattr(main_window, "_video_preview_fsr_gl_item", None))
    if pair[0] is not None:
        return pair
    pair = _visible_item_rect(getattr(main_window, "_video_preview_nis_gl_item", None))
    if pair[0] is not None:
        return pair
    pair = _visible_item_rect(getattr(main_window, "_video_preview_blend_gl_item", None))
    if pair[0] is not None:
        return pair

    overlay_item = getattr(main_window, "_screenshot_overlay_item", None)
    for item in scene.items():
        if (
            isinstance(item, QtWidgets.QGraphicsPixmapItem)
            and item is not overlay_item
            and item.isVisible()
        ):
            return item, item.boundingRect()

    for item in scene.items():
        if isinstance(item, QtWidgets.QGraphicsPixmapItem) and item is not overlay_item:
            return item, item.boundingRect()
    return None, None


def composite_fsr_preview_overlay_if_needed(
    main_window: "MainWindow",
    gv: QtWidgets.QGraphicsView,
) -> None:
    """
    Dibuja el overlay FSR en OpenGL tras pintar la escena.

    Qt pinta el viewport OpenGL desde QGraphicsView::paintEvent creando un
    QPainter sobre el hijo viewport; no entrega QEvent::Paint al QOpenGLWidget,
    así que VisoMasterPreviewOpenGLViewport.paintEvent no se ejecuta. Este
    hook debe llamarse al final de VisoMasterPreviewGraphicsView.paintEvent.
    """
    if not preview_fsr1_gpu_display_enabled(main_window):
        return
    try:
        from app.ui.widgets.preview_opengl_viewport_widget import (
            VisoMasterPreviewOpenGLViewport,
        )
    except ImportError:
        return
    if VisoMasterPreviewOpenGLViewport is None:
        return
    vp = gv.viewport()
    if not isinstance(vp, VisoMasterPreviewOpenGLViewport):
        return
    if screenshot_overlay_visible(main_window):
        return
    item = getattr(main_window, "_video_preview_fsr_gl_item", None)
    if item is None:
        return
    try:
        if not item.isVisible():
            return
    except RuntimeError:
        return
    try:
        item.render_gl_in_viewport(vp, gv)
    except Exception:
        pass
    _notify_preview_spatial_resolution_overlay_deferred(main_window, item, "fsr")


def composite_nis_preview_overlay_if_needed(
    main_window: "MainWindow",
    gv: QtWidgets.QGraphicsView,
) -> None:
    if not preview_nis_gpu_display_enabled(main_window):
        return
    try:
        from app.ui.widgets.preview_opengl_viewport_widget import (
            VisoMasterPreviewOpenGLViewport,
        )
    except ImportError:
        return
    if VisoMasterPreviewOpenGLViewport is None:
        return
    vp = gv.viewport()
    if not isinstance(vp, VisoMasterPreviewOpenGLViewport):
        return
    if screenshot_overlay_visible(main_window):
        return
    item = getattr(main_window, "_video_preview_nis_gl_item", None)
    if item is None:
        return
    try:
        if not item.isVisible():
            return
    except RuntimeError:
        return
    try:
        item.render_gl_in_viewport(vp, gv)
    except Exception:
        pass
    _notify_preview_spatial_resolution_overlay_deferred(main_window, item, "nis")


def invalidate_video_preview_blend_gl_item_ref(main_window: "MainWindow") -> None:
    """Call after scene.clear() (or similar): the C++ QGraphicsItem is destroyed but Python may still hold a wrapper."""
    main_window._video_preview_blend_gl_item = None
    main_window._video_preview_fsr_gl_item = None
    main_window._video_preview_nis_gl_item = None
    setattr(main_window, "_gv_preview_pixmap_item", None)


def _cached_graphics_view_pixmap_item(
    main_window: "MainWindow", scene: QtWidgets.QGraphicsScene | None
) -> QtWidgets.QGraphicsPixmapItem | None:
    """Reuse the preview pixmap item ref; avoids O(n) scene.items() on every interpolation tick."""
    if scene is None:
        setattr(main_window, "_gv_preview_pixmap_item", None)
        return None
    cached = getattr(main_window, "_gv_preview_pixmap_item", None)
    if cached is not None:
        try:
            if (
                isinstance(cached, QtWidgets.QGraphicsPixmapItem)
                and cached.scene() is scene
            ):
                return cached
        except RuntimeError:
            pass
    overlay_item = getattr(main_window, "_screenshot_overlay_item", None)
    for item in scene.items():
        if isinstance(item, QtWidgets.QGraphicsPixmapItem) and item is not overlay_item:
            main_window._gv_preview_pixmap_item = item
            return item
    main_window._gv_preview_pixmap_item = None
    return None


# ---------------------------------------------------------------------------
# Session screenshot overlay (see screenshot_actions)
# ---------------------------------------------------------------------------
_SCREENSHOT_OVERLAY_Z = 10000.0


def _item_belongs_to_scene(item, scene) -> bool:
    try:
        return item is not None and item.scene() is scene
    except RuntimeError:
        return False


def get_base_pixmap_item(
    main_window: "MainWindow",
) -> QtWidgets.QGraphicsPixmapItem | None:
    """Live preview pixmap item, never the session screenshot overlay."""
    return _cached_graphics_view_pixmap_item(
        main_window, main_window.graphicsViewFrame.scene()
    )


def get_screenshot_overlay_item(
    main_window: "MainWindow",
) -> QtWidgets.QGraphicsPixmapItem | None:
    scene = main_window.graphicsViewFrame.scene()
    overlay_item = getattr(main_window, "_screenshot_overlay_item", None)
    return overlay_item if _item_belongs_to_scene(overlay_item, scene) else None


def screenshot_overlay_visible(main_window: "MainWindow") -> bool:
    overlay_item = get_screenshot_overlay_item(main_window)
    try:
        return overlay_item is not None and overlay_item.isVisible()
    except RuntimeError:
        return False


def ensure_screenshot_overlay_item(
    main_window: "MainWindow",
) -> QtWidgets.QGraphicsPixmapItem:
    """Create or reuse the top-level session screenshot item."""
    overlay_item = get_screenshot_overlay_item(main_window)
    if overlay_item is None:
        overlay_item = QtWidgets.QGraphicsPixmapItem()
        overlay_item.setTransformationMode(
            QtCore.Qt.TransformationMode.SmoothTransformation
        )
        overlay_item.setZValue(_SCREENSHOT_OVERLAY_Z)
        main_window.graphicsViewFrame.scene().addItem(overlay_item)
        main_window._screenshot_overlay_item = overlay_item
    return overlay_item


def get_display_pixmap_item(main_window: "MainWindow"):
    """Item currently shown to the user: the screenshot overlay, else the live frame."""
    if screenshot_overlay_visible(main_window):
        return get_screenshot_overlay_item(main_window)
    item, _rect = primary_preview_graphics_item_for_fit(main_window)
    return item


def get_last_preview_frame_source(main_window: "MainWindow"):
    """Last frame handed to the preview: a QPixmap or a BGR ndarray (GL paths).

    GL blend / FSR / NIS paths leave the QGraphicsPixmapItem hidden and stale, so
    screenshots read the source recorded by update_graphics_view instead.
    """
    source = getattr(main_window, "_last_preview_frame_source", None)
    if isinstance(source, QtGui.QPixmap) and not source.isNull():
        return source
    if isinstance(source, np.ndarray) and source.size > 0:
        return source
    pixmap_item = get_base_pixmap_item(main_window)
    if pixmap_item is not None and not pixmap_item.pixmap().isNull():
        return pixmap_item.pixmap()
    return None


def _record_last_preview_frame_source(
    main_window: "MainWindow",
    pixmap: QtGui.QPixmap,
    gpu_blend,
    preview_frame_bgr,
    source_frame: np.ndarray | None = None,
) -> None:
    if source_frame is not None:
        source = source_frame
    elif gpu_blend is not None:
        source = gpu_blend[1]
    elif preview_frame_bgr is not None:
        source = preview_frame_bgr
    elif pixmap is not None and not pixmap.isNull():
        source = pixmap
    else:
        source = None
    main_window._last_preview_frame_source = source
    take_button = getattr(main_window, "takeScreenshotButton", None)
    if take_button is not None:
        take_button.setEnabled(source is not None)


def _sync_screenshot_overlay(main_window: "MainWindow") -> None:
    """Keep a visible session screenshot on top while the live frame updates below."""
    show_button = getattr(main_window, "showScreenshotButton", None)
    session_screenshot = getattr(main_window, "session_screenshot", None)
    if (
        show_button is None
        or not show_button.isChecked()
        or session_screenshot is None
        or session_screenshot.isNull()
    ):
        return
    overlay_item = ensure_screenshot_overlay_item(main_window)
    if overlay_item.pixmap().cacheKey() != session_screenshot.cacheKey():
        overlay_item.setPixmap(session_screenshot)
    if not overlay_item.isVisible():
        overlay_item.show()
        update_screenshot_badge(main_window)


_SCREENSHOT_BADGE_STYLE = (
    "QLabel { background-color: rgba(230, 140, 20, 215); color: #ffffff; "
    "padding: 4px 10px; border-radius: 4px; font-size: 12px; font-weight: bold; }"
)


def _position_screenshot_badge(main_window: "MainWindow", badge, margin: int = 8):
    badge.adjustSize()
    vw = main_window.graphicsViewFrame.width()
    badge.move(max(margin, (vw - badge.width()) // 2), margin)
    badge.raise_()


def update_screenshot_badge(main_window: "MainWindow") -> None:
    """Show a top-centre badge while the session screenshot covers the live preview."""
    visible = screenshot_overlay_visible(main_window)
    badge = getattr(main_window, "previewScreenshotBadge", None)
    if badge is None:
        if not visible:
            return
        view = main_window.graphicsViewFrame
        if not isinstance(view, QtWidgets.QWidget):
            return
        badge = QtWidgets.QLabel(view)
        badge.setObjectName("previewScreenshotBadge")
        badge.setStyleSheet(_SCREENSHOT_BADGE_STYLE)
        badge.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
        )
        main_window.previewScreenshotBadge = badge
    if visible:
        frame_number = int(getattr(main_window, "session_screenshot_frame_number", 0))
        badge.setText(
            f"SCREENSHOT · frame {frame_number} — showing the captured frame, "
            "not the live preview"
        )
        _position_screenshot_badge(main_window, badge)
    badge.setVisible(visible)


def _blend_gl_item_still_valid(
    item, scene: QtWidgets.QGraphicsScene
) -> bool:
    if item is None:
        return False
    try:
        sc = item.scene()
    except RuntimeError:
        return False
    return sc is scene


def bump_graphics_view_repaint(main_window: "MainWindow", *, sync: bool = False) -> None:
    """Nudge QGraphicsView + viewport so OpenGL repaints are not dropped (helps decoupled presenter / overlays)."""
    gv = main_window.graphicsViewFrame
    vp = gv.viewport()
    gl_vp = getattr(main_window, "_video_preview_opengl_viewport_active", False)
    if vp is not None:
        if sync and gl_vp:
            vp.repaint()
        else:
            vp.update()
    # With QOpenGLWidget viewport, updating the view as well doubles Qt's scheduling work.
    if not gl_vp:
        gv.update()


def _get_or_create_blend_gl_item(
    main_window: "MainWindow", scene: QtWidgets.QGraphicsScene
):
    from app.ui.widgets.video_preview_blend_gl_item import VideoBlendOpenGLItem

    item = getattr(main_window, "_video_preview_blend_gl_item", None)
    if not _blend_gl_item_still_valid(item, scene):
        invalidate_video_preview_blend_gl_item_ref(main_window)
        item = VideoBlendOpenGLItem()
        scene.addItem(item)
        main_window._video_preview_blend_gl_item = item
    return item


def _get_or_create_fsr_gl_item(
    main_window: "MainWindow", scene: QtWidgets.QGraphicsScene
):
    from app.ui.widgets.video_preview_fsr_gl_item import VideoPreviewFsrGlItem

    item = getattr(main_window, "_video_preview_fsr_gl_item", None)
    if not _blend_gl_item_still_valid(item, scene):
        main_window._video_preview_fsr_gl_item = None
        item = VideoPreviewFsrGlItem()
        scene.addItem(item)
        main_window._video_preview_fsr_gl_item = item
    return item


def _get_or_create_nis_gl_item(
    main_window: "MainWindow", scene: QtWidgets.QGraphicsScene
):
    from app.ui.widgets.video_preview_nis_gl_item import VideoPreviewNisGlItem

    item = getattr(main_window, "_video_preview_nis_gl_item", None)
    if not _blend_gl_item_still_valid(item, scene):
        main_window._video_preview_nis_gl_item = None
        item = VideoPreviewNisGlItem()
        scene.addItem(item)
        main_window._video_preview_nis_gl_item = item
    return item


def _preview_scene_rect_size_changed(
    prev: QtCore.QRectF, scene_rect: QtCore.QRectF
) -> bool:
    """True si cambió el tamaño lógico del preview (p. ej. enhancer 4× o desactivar)."""
    return (
        abs(prev.width() - scene_rect.width()) > 0.5
        or abs(prev.height() - scene_rect.height()) > 0.5
    )


# @misc_helpers.benchmark  (Keep this decorator if you have it)
def update_graphics_view(
    main_window: "MainWindow",
    pixmap: QtGui.QPixmap,
    current_frame_number: int,
    reset_fit: bool = False,
    size_mode: str = "preserve_previous_pixmap_size",
    *,
    gpu_blend: tuple[np.ndarray, np.ndarray, float] | None = None,
    preview_frame_bgr: np.ndarray | None = None,
    source_frame: np.ndarray | None = None,
):
    """``source_frame``: the full BGR frame when ``pixmap`` may be a reduced copy."""
    _record_last_preview_frame_source(
        main_window, pixmap, gpu_blend, preview_frame_bgr, source_frame
    )
    _update_graphics_view_impl(
        main_window,
        pixmap,
        current_frame_number,
        reset_fit,
        size_mode,
        gpu_blend=gpu_blend,
        preview_frame_bgr=preview_frame_bgr,
    )
    _sync_screenshot_overlay(main_window)


def _update_graphics_view_impl(
    main_window: "MainWindow",
    pixmap: QtGui.QPixmap,
    current_frame_number: int,
    reset_fit: bool = False,
    size_mode: str = "preserve_previous_pixmap_size",
    *,
    gpu_blend: tuple[np.ndarray, np.ndarray, float] | None = None,
    preview_frame_bgr: np.ndarray | None = None,
):
    # print('(update_graphics_view) current_frame_number', current_frame_number)

    # Update the video seek slider and line edit safely to avoid recursive signal firing
    if main_window.videoSeekSlider.value() != current_frame_number:
        main_window.videoSeekSlider.blockSignals(True)
        main_window.videoSeekSlider.setValue(current_frame_number)
        main_window.videoSeekSlider.blockSignals(False)

    current_text = main_window.videoSeekLineEdit.text()
    if current_text != str(current_frame_number):
        main_window.videoSeekLineEdit.setText(str(current_frame_number))

    scene = main_window.graphicsViewFrame.scene()
    pixmap_item = _cached_graphics_view_pixmap_item(main_window, scene)

    blend_item = getattr(main_window, "_video_preview_blend_gl_item", None)
    if not _blend_gl_item_still_valid(blend_item, scene):
        if blend_item is not None:
            invalidate_video_preview_blend_gl_item_ref(main_window)
        blend_item = None

    fsr_item = getattr(main_window, "_video_preview_fsr_gl_item", None)
    if not _blend_gl_item_still_valid(fsr_item, scene):
        main_window._video_preview_fsr_gl_item = None
        fsr_item = None

    nis_item = getattr(main_window, "_video_preview_nis_gl_item", None)
    if not _blend_gl_item_still_valid(nis_item, scene):
        main_window._video_preview_nis_gl_item = None
        nis_item = None

    if gpu_blend is not None and ensure_video_preview_opengl_viewport(main_window):
        prev_bgr, curr_bgr, bw = gpu_blend
        b_item = _get_or_create_blend_gl_item(main_window, scene)
        if getattr(b_item, "_gl_failed", False):
            b_item.reset_gl_state()
        b_item.set_blend_frames(
            prev_bgr,
            curr_bgr,
            float(bw),
            preview_linear_blend_shader_mode_int(main_window),
        )
        b_item.setVisible(True)
        if fsr_item is not None:
            fsr_item.setVisible(False)
        if nis_item is not None:
            nis_item.setVisible(False)
        if pixmap_item is None:
            pixmap_item = QtWidgets.QGraphicsPixmapItem()
            pixmap_item.setTransformationMode(
                QtCore.Qt.TransformationMode.SmoothTransformation
            )
            scene.addItem(pixmap_item)
            main_window._gv_preview_pixmap_item = pixmap_item
        pixmap_item.setVisible(False)
        scene_rect = b_item.boundingRect()
        gv = main_window.graphicsViewFrame
        prev = gv.sceneRect()
        size_changed = _preview_scene_rect_size_changed(prev, scene_rect)
        if size_changed:
            gv.setSceneRect(scene_rect)
        if reset_fit or size_changed:
            fit_image_to_view(main_window, b_item, scene_rect)
        record_preview_frame_tick(main_window)
        bump_graphics_view_repaint(main_window, sync=True)
        return

    use_nis = (
        preview_frame_bgr is not None
        and preview_frame_bgr.ndim == 3
        and preview_frame_bgr.shape[2] == 3
        and preview_nis_gpu_display_enabled(main_window)
        and ensure_video_preview_opengl_viewport(main_window)
    )
    if use_nis:
        n_it = _get_or_create_nis_gl_item(main_window, scene)
        if getattr(n_it, "_gl_failed", False):
            n_it.reset_gl_state()
        h0, w0 = int(preview_frame_bgr.shape[0]), int(preview_frame_bgr.shape[1])
        scale_pct = preview_nis_source_scale_percent(main_window)
        if scale_pct < 100.0:
            nw = max(1, int(round(w0 * scale_pct / 100.0)))
            nh = max(1, int(round(h0 * scale_pct / 100.0)))
            frame_for_nis = cv2.resize(
                preview_frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA
            )
        else:
            frame_for_nis = preview_frame_bgr
        n_it.set_frame_sharpness(
            frame_for_nis,
            preview_nis_sharpness_0_1(main_window),
            layout_hw=(h0, w0),
            display_frame=current_frame_number,
            use_compute_shaders=preview_nis_compute_shaders_enabled(main_window),
        )
        n_it.setVisible(True)
        if blend_item is not None and _blend_gl_item_still_valid(blend_item, scene):
            blend_item.setVisible(False)
        if fsr_item is not None and _blend_gl_item_still_valid(fsr_item, scene):
            fsr_item.setVisible(False)
        if pixmap_item is None:
            pixmap_item = QtWidgets.QGraphicsPixmapItem()
            pixmap_item.setTransformationMode(
                QtCore.Qt.TransformationMode.SmoothTransformation
            )
            scene.addItem(pixmap_item)
            main_window._gv_preview_pixmap_item = pixmap_item
        pixmap_item.setVisible(False)
        scene_rect = n_it.boundingRect()
        gv = main_window.graphicsViewFrame
        prev = gv.sceneRect()
        size_changed = _preview_scene_rect_size_changed(prev, scene_rect)
        if size_changed:
            gv.setSceneRect(scene_rect)
        if reset_fit or size_changed:
            fit_image_to_view(main_window, n_it, scene_rect)
        record_preview_frame_tick(main_window)
        bump_graphics_view_repaint(main_window, sync=True)
        return

    use_fsr = (
        preview_frame_bgr is not None
        and preview_frame_bgr.ndim == 3
        and preview_frame_bgr.shape[2] == 3
        and preview_fsr1_gpu_display_enabled(main_window)
        and ensure_video_preview_opengl_viewport(main_window)
    )
    if use_fsr:
        f_item = _get_or_create_fsr_gl_item(main_window, scene)
        if getattr(f_item, "_gl_failed", False):
            f_item.reset_gl_state()
        h0, w0 = int(preview_frame_bgr.shape[0]), int(preview_frame_bgr.shape[1])
        scale_pct = preview_fsr1_source_scale_percent(main_window)
        if scale_pct < 100.0:
            nw = max(1, int(round(w0 * scale_pct / 100.0)))
            nh = max(1, int(round(h0 * scale_pct / 100.0)))
            frame_for_fsr = cv2.resize(
                preview_frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA
            )
        else:
            frame_for_fsr = preview_frame_bgr
        f_item.set_frame_sharpness(
            frame_for_fsr,
            preview_fsr1_sharpness(main_window),
            layout_hw=(h0, w0),
            display_frame=current_frame_number,
            use_pipeline_shaders=preview_fsr1_pipeline_shaders_enabled(main_window),
        )
        f_item.setVisible(True)
        if nis_item is not None and _blend_gl_item_still_valid(nis_item, scene):
            nis_item.setVisible(False)
        if blend_item is not None and _blend_gl_item_still_valid(blend_item, scene):
            blend_item.setVisible(False)
        if pixmap_item is None:
            pixmap_item = QtWidgets.QGraphicsPixmapItem()
            pixmap_item.setTransformationMode(
                QtCore.Qt.TransformationMode.SmoothTransformation
            )
            scene.addItem(pixmap_item)
            main_window._gv_preview_pixmap_item = pixmap_item
        pixmap_item.setVisible(False)
        scene_rect = f_item.boundingRect()
        gv = main_window.graphicsViewFrame
        prev = gv.sceneRect()
        size_changed = _preview_scene_rect_size_changed(prev, scene_rect)
        if size_changed:
            gv.setSceneRect(scene_rect)
        if reset_fit or size_changed:
            fit_image_to_view(main_window, f_item, scene_rect)
        record_preview_frame_tick(main_window)
        bump_graphics_view_repaint(main_window, sync=True)
        return

    if blend_item is not None and _blend_gl_item_still_valid(blend_item, scene):
        blend_item.setVisible(False)
    if fsr_item is not None and _blend_gl_item_still_valid(fsr_item, scene):
        fsr_item.setVisible(False)
    if nis_item is not None and _blend_gl_item_still_valid(nis_item, scene):
        nis_item.setVisible(False)

    # Resize the pixmap if necessary (e.g., face compare or mask compare mode).
    # Solo si la resolución intrínseca no cambió: si cambió (enhancer, otro clip),
    # escalar el pixmap nuevo al bbox antiguo rompe el zoom y rellena con upscale falso.
    if pixmap_item and size_mode == "preserve_previous_pixmap_size":
        pm_prev = pixmap_item.pixmap()
        # A reduced pixmap already measures the full frame, see
        # get_preview_pixmap_from_frame: never enlarge it here.
        same_intrinsic = (
            pm_prev is not None
            and not pm_prev.isNull()
            and not pixmap.isNull()
            and pm_prev.devicePixelRatio() == pixmap.devicePixelRatio() == 1.0
            and pm_prev.width() == pixmap.width()
            and pm_prev.height() == pixmap.height()
        )
        if same_intrinsic:
            bounding_rect = pixmap_item.boundingRect()
            b_width = int(bounding_rect.width())  # Explicit cast to int for PySide6 safety
            b_height = int(
                bounding_rect.height()
            )  # Explicit cast to int for PySide6 safety

            # If the old pixmap bounding rect is larger than the new pixmap, scale the new one
            if b_width > pixmap.width() and b_height > pixmap.height():
                pixmap = pixmap.scaled(
                    b_width,
                    b_height,
                    QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                    QtCore.Qt.TransformationMode.SmoothTransformation,  # Added smooth filter
                )

    # Update or create pixmap item
    if pixmap_item:
        pixmap_item.setPixmap(pixmap)  # Update the pixmap of the existing item
        pixmap_item.setVisible(True)
    else:
        pixmap_item = QtWidgets.QGraphicsPixmapItem(pixmap)
        pixmap_item.setTransformationMode(
            QtCore.Qt.TransformationMode.SmoothTransformation
        )
        scene.addItem(pixmap_item)
        main_window._gv_preview_pixmap_item = pixmap_item

    # Set the scene rectangle to the bounding rectangle of the pixmap
    scene_rect = pixmap_item.boundingRect()
    gv = main_window.graphicsViewFrame
    prev = gv.sceneRect()
    size_changed = _preview_scene_rect_size_changed(prev, scene_rect)
    if size_changed:
        gv.setSceneRect(scene_rect)

    # Ajustar al viewport si se pidió explícitamente o si cambió el tamaño del contenido
    # (p. ej. frame enhancer ×2/×4 sin invalidar la matriz de zoom heredada).
    if reset_fit or size_changed:
        fit_image_to_view(main_window, pixmap_item, scene_rect)

    record_preview_frame_tick(main_window)
    bump_graphics_view_repaint(main_window)


def zoom_andfit_image_to_view_onchange(main_window: "MainWindow", new_transform):
    """Restore the previous transform (zoom and pan state) and update the view."""
    main_window.graphicsViewFrame.setTransform(new_transform, combine=False)


def _session_fps_line(main_window: "MainWindow", now: float) -> str | None:
    """Second line: 'AVG: X.X FPS' live while playing, frozen after Stop, '—' until
    there are samples. Only for media with playback (video/webcam/screen)."""
    vp = main_window.video_processor
    frozen = getattr(main_window, "_preview_session_fps_frozen", None)
    active = getattr(main_window, "_playback_preview_fps_active", False)
    has_playback_media = vp.file_type in ("video", "webcam", "screen")

    live_avg: float | None = None
    if active and vp.processing and has_playback_media:
        t0 = getattr(main_window, "_playback_session_fps_measure_t0", None)
        n = int(getattr(main_window, "_playback_session_fps_frames", 0))
        if t0 is not None:
            elapsed = now - float(t0)
            if elapsed >= 0.12 and n >= 2:
                live_avg = float(n) / elapsed

    if live_avg is not None:
        return f"AVG: {live_avg:.1f} FPS"
    if frozen is not None:
        return f"AVG: {frozen:.1f} FPS"
    if has_playback_media:
        return "AVG: — FPS"
    return None


def _set_preview_fps_label(main_window: "MainWindow", inst_text: str, now: float) -> None:
    line2 = _session_fps_line(main_window, now)
    if line2:
        main_window.previewFpsLabel.setText(f"{inst_text}\n{line2}")
    else:
        main_window.previewFpsLabel.setText(inst_text)
    _layout_preview_fps_label(main_window)


def _layout_preview_fps_label(main_window: "MainWindow") -> None:
    """Resize the FPS label so multi-line text (e.g. session line) is not clipped."""
    main_window.previewFpsLabel.adjustSize()
    position_preview_overlay_labels(main_window)


def _any_target_face_restorer_enabled(main_window: "MainWindow") -> bool:
    params = getattr(main_window, "parameters", None)
    if not isinstance(params, dict):
        return False
    for p in params.values():
        if not isinstance(p, dict):
            continue
        if p.get("FaceRestorerEnableToggle"):
            return True
        if p.get("FaceRestorerEnable2Toggle"):
            return True
    return False


def _compact_interp_method_label(method: str) -> str:
    """Single-line shorthand for interpolation method (fits overlay width)."""
    m = str(method).strip()
    aliases = {
        "Linear (GPU)": "Linear GPU",
        "Neural (ONNX)": "Neural ONNX",
        "NVIDIA (RTX 40/50)": "NVIDIA",
        "Linear (OpenGL)": "Linear GL",
        "Linear (CPU)": "Linear CPU",
    }
    if m in aliases:
        return aliases[m]
    collapsed = " ".join(m.split())
    return (collapsed[:32] + "…") if len(collapsed) > 32 else collapsed


def _preview_spatial_resolution_line(
    main_window: "MainWindow", item_attr: str
) -> str | None:
    """Texel size fed to the scaler → on-screen pass size (preview item footprint)."""
    item = getattr(main_window, item_attr, None)
    if item is None:
        return None
    src = getattr(item, "_preview_overlay_src_wh", None)
    tgt = getattr(item, "_preview_overlay_tgt_wh", None)
    if (
        not isinstance(src, tuple)
        or len(src) != 2
        or not isinstance(tgt, tuple)
        or len(tgt) != 2
    ):
        return None
    sw, sh = int(src[0]), int(src[1])
    tw, th = int(tgt[0]), int(tgt[1])
    return f"{sw}×{sh} → {tw}×{th}"


def _notify_preview_spatial_resolution_overlay(
    main_window: "MainWindow",
    item: object,
    kind: str,
) -> None:
    """Re-run active-settings overlay when FSR/NIS source→target pixels change (e.g. resize)."""
    cache_attr = "_preview_spatial_resolution_overlay_key"
    key: tuple[object, ...] | None = None
    if item is not None:
        src = getattr(item, "_preview_overlay_src_wh", None)
        tgt = getattr(item, "_preview_overlay_tgt_wh", None)
        if (
            isinstance(src, tuple)
            and len(src) == 2
            and isinstance(tgt, tuple)
            and len(tgt) == 2
        ):
            key = (
                kind,
                id(item),
                int(src[0]),
                int(src[1]),
                int(tgt[0]),
                int(tgt[1]),
            )
    prev = getattr(main_window, cache_attr, None)
    if key == prev:
        return
    setattr(main_window, cache_attr, key)
    update_preview_active_settings_overlay(main_window)


def _notify_preview_spatial_resolution_overlay_deferred(
    main_window: "MainWindow",
    item: object,
    kind: str,
) -> None:
    """Evita setText/move de QLabel durante paintEvent del preview (reentrada → bloqueo)."""

    def _run() -> None:
        try:
            _notify_preview_spatial_resolution_overlay(main_window, item, kind)
        except Exception:
            pass

    app = QtCore.QCoreApplication.instance()
    if app is None:
        _run()
    else:
        QtCore.QTimer.singleShot(0, _run)


def build_preview_active_settings_text(main_window: "MainWindow") -> str:
    """One English line per enabled option; empty string if none."""
    ctrl = main_window.control
    lines: list[str] = []

    if _any_target_face_restorer_enabled(main_window):
        lines.append("Face restorer")

    swap_btn = getattr(main_window, "swapfacesButton", None)
    if swap_btn is not None and swap_btn.isChecked():
        lines.append("Swap on")

    if (
        ctrl.get("DenoiserUNetEnableBeforeRestorersToggle", False)
        or ctrl.get("DenoiserAfterFirstRestorerToggle", False)
        or ctrl.get("DenoiserAfterRestorersToggle", False)
    ):
        lines.append("Denoiser")

    if ctrl.get("FrameEnhancerEnableToggle", False):
        lines.append("Frame enhancer")

    if ctrl.get("AutoSwapToggle", False):
        lines.append("Auto-swap")

    if ctrl.get("KeepInputToggle", False):
        lines.append("Keep input")

    if ctrl.get("SwapOnlyBestMatchEnableToggle", False):
        lines.append("Swap: best match only")

    if ctrl.get("FaceTrackingEnableToggle", False):
        lines.append("Face tracking")

    if ctrl.get("KPSSmoothingEnableToggle", False):
        lines.append("KPS smoothing")

    if ctrl.get("PreviewFrameGenEnableToggle", False):
        short = _compact_interp_method_label(
            str(ctrl.get("FrameInterpolationMethodSelection", ""))
        )
        lines.append(f"Interpolation: {short}" if short else "Interpolation")

    if preview_fsr1_gpu_display_enabled(main_window):
        if preview_fsr1_pipeline_shaders_enabled(main_window):
            lines.append("FSR1 preview (EASU+RCAS)")
        else:
            lines.append("FSR1 preview — blit only (no FSR shaders)")
        try:
            sc = int(round(float(preview_fsr1_source_scale_percent(main_window))))
        except (TypeError, ValueError):
            sc = 100
        if sc < 100:
            lines.append(f"FSR1 source scale {sc}%")
        res = _preview_spatial_resolution_line(
            main_window, "_video_preview_fsr_gl_item"
        )
        if res:
            lines.append(res)

    if preview_nis_gpu_display_enabled(main_window):
        if preview_nis_compute_shaders_enabled(main_window):
            lines.append("NIS preview (NVScaler compute)")
        else:
            lines.append("NIS preview — blit only (no compute)")
        try:
            scn = int(round(float(preview_nis_source_scale_percent(main_window))))
        except (TypeError, ValueError):
            scn = 100
        if scn < 100:
            lines.append(f"NIS source scale {scn}%")
        res_n = _preview_spatial_resolution_line(
            main_window, "_video_preview_nis_gl_item"
        )
        if res_n:
            lines.append(res_n)

    if ctrl.get("VideoPlaybackCustomFpsToggle"):
        fps_v = ctrl.get("VideoPlaybackCustomFpsSlider", "—")
        lines.append(f"Playback FPS (custom): {fps_v}")

    if ctrl.get("VideoPlaybackBufferingToggle", False):
        lines.append("Playback buffering")

    if ctrl.get("VideoPlaybackLoopToggle", False):
        lines.append("Playback loop")

    if ctrl.get("SendVirtCamFramesEnableToggle", False):
        lines.append("Virtual camera")

    prof_mode = str(ctrl.get("PipelineProfileDisplayModeSelection", "Off"))
    if prof_mode == "Preview overlay":
        lines.append("Pipeline profile: preview")
    elif prof_mode == "Dock panel":
        lines.append("Pipeline profile: dock")
    elif prof_mode == "Overlay + dock":
        lines.append("Pipeline profile: preview + dock")

    if ctrl.get("VideoPlaybackBenchSameFrameToggle", False):
        lines.append("Benchmark: same frame")

    return "\n".join(lines)


def update_preview_active_settings_overlay(main_window: "MainWindow") -> None:
    """Bottom-right preview hint: shows only lines for settings that are currently enabled."""
    lbl = getattr(main_window, "previewActiveSettingsLabel", None)
    if lbl is None:
        return
    text = build_preview_active_settings_text(main_window).strip()
    lbl.setText(text)
    lbl.setVisible(bool(text))
    lbl.adjustSize()
    position_preview_overlay_labels(main_window)


def position_preview_overlay_labels(main_window: "MainWindow") -> None:
    """Position FPS top-left, media metadata bottom-left; pipeline profile top-right;
    active-settings hint bottom-right."""
    margin = 8
    fps_lbl = main_window.previewFpsLabel
    meta_lbl = main_window.previewMediaMetaLabel
    prof_lbl = main_window.previewPipelineProfileLabel
    vw = main_window.graphicsViewFrame.width()
    vh = main_window.graphicsViewFrame.height()
    fps_lbl.move(margin, margin)
    meta_lbl.adjustSize()
    if meta_lbl.isVisible() and meta_lbl.text().strip():
        meta_lbl.move(margin, max(margin, vh - meta_lbl.height() - margin))
        meta_lbl.raise_()
    fps_lbl.raise_()
    prof_lbl.adjustSize()
    if prof_lbl.isVisible():
        prof_lbl.move(max(margin, vw - prof_lbl.width() - margin), margin)
        prof_lbl.raise_()
    step_times_lbl = getattr(main_window, "step_times_indicator", None)
    if step_times_lbl is not None and not step_times_lbl.isHidden():
        step_times_lbl.place()
    settings_lbl = getattr(main_window, "previewActiveSettingsLabel", None)
    if settings_lbl is not None:
        settings_lbl.adjustSize()
        if settings_lbl.isVisible() and settings_lbl.text().strip():
            settings_lbl.move(
                max(margin, vw - settings_lbl.width() - margin),
                max(margin, vh - settings_lbl.height() - margin),
            )
            settings_lbl.raise_()
    badge = getattr(main_window, "previewScreenshotBadge", None)
    if badge is not None and badge.isVisible():
        _position_screenshot_badge(main_window, badge, margin)
    notif_lbl = getattr(main_window, "previewNotificationLabel", None)
    if notif_lbl is not None and notif_lbl.isVisible():
        notif_lbl.adjustSize()
        x = max(margin, (vw - notif_lbl.width()) // 2)
        y = max(margin, vh - notif_lbl.height() - margin)
        notif_lbl.move(x, y)
        notif_lbl.raise_()


def position_preview_fps_label(main_window: "MainWindow") -> None:
    """Backward-compatible alias: reposition preview overlays."""
    position_preview_overlay_labels(main_window)


def update_preview_media_metadata(main_window: "MainWindow") -> None:
    """Update the preview metadata block (container, resolution, codec, etc.)."""
    main_window._preview_session_fps_frozen = None
    vp = main_window.video_processor
    wi = wb = None
    sb = getattr(main_window, "selected_video_button", None)
    screen_mon = -1
    if sb is not None and getattr(sb, "file_type", None) == "webcam":
        wi = sb.webcam_index
        wb = sb.webcam_backend
    if vp.file_type == "screen":
        try:
            screen_mon = int(main_window.control.get("ScreenCaptureMonitorSelection", 1))
        except (TypeError, ValueError):
            screen_mon = 1
    text = misc_helpers.build_preview_media_metadata_text(
        file_type=vp.file_type,
        media_path=vp.media_path,
        fps=float(vp.fps or 0),
        max_frame_number=int(vp.max_frame_number),
        media_capture=vp.media_capture,
        frame=vp.current_frame,
        webcam_index=wi if wi is not None else -1,
        webcam_backend=wb if wb is not None else -1,
        screen_monitor_index=screen_mon,
    )
    meta = main_window.previewMediaMetaLabel
    meta.setText(text)
    meta.setVisible(bool(text.strip()))
    meta.adjustSize()
    now = time.perf_counter()
    _set_preview_fps_label(main_window, "— FPS", now)
    update_preview_active_settings_overlay(main_window)


def start_playback_fps_preview_session(main_window: "MainWindow") -> None:
    """Start session-average FPS measurement from Play (video or webcam)."""
    from app.ui.widgets.actions import pipeline_profile_actions as _ppa_sess

    main_window._preview_fps_sec_last_fire = time.perf_counter()
    main_window._preview_fps_sec_frames = 0
    main_window._playback_preview_fps_active = True
    main_window._preview_session_fps_frozen = None
    _t0 = time.perf_counter()
    main_window._playback_session_warmup_until = _t0 + _SESSION_FPS_WARMUP_SEC
    main_window._playback_session_fps_measure_t0 = None
    main_window._playback_session_fps_frames = 0
    _ppa_sess.clear_pipeline_profile_session_samples(main_window)


def reset_playback_fps_preview_session(main_window: "MainWindow") -> None:
    """On stop, freeze session-average FPS; value remains visible on the 'AVG:' line."""
    main_window._preview_fps_sec_last_fire = time.perf_counter()
    main_window._preview_fps_sec_frames = 0
    now = time.perf_counter()
    frozen_new: float | None = None
    had_active_session = main_window._playback_preview_fps_active
    if had_active_session:
        mt0 = getattr(main_window, "_playback_session_fps_measure_t0", None)
        n = int(getattr(main_window, "_playback_session_fps_frames", 0))
        if mt0 is not None and now > float(mt0) and n > 0:
            frozen_new = float(n) / (now - float(mt0))

    main_window._playback_preview_fps_active = False
    main_window._playback_session_warmup_until = 0.0
    main_window._playback_session_fps_measure_t0 = None
    main_window._playback_session_fps_frames = 0

    if frozen_new is not None:
        main_window._preview_session_fps_frozen = frozen_new
    elif had_active_session:
        main_window._preview_session_fps_frozen = None

    from app.ui.widgets.actions import pipeline_profile_actions as ppa

    ppa.print_pipeline_profile_session_report(main_window)
    ppa.reset_pipeline_profile_state(main_window)
    update_pipeline_profile_overlay(main_window, None)

    _set_preview_fps_label(main_window, "— FPS", now)


def on_preview_fps_second_tick(main_window: "MainWindow") -> None:
    """
    Once per second: set the first-line FPS to the average preview redraw rate
    over that interval (frame count / elapsed wall time since last tick).
    """
    now = time.perf_counter()
    last = float(getattr(main_window, "_preview_fps_sec_last_fire", 0.0))
    if last <= 0.0:
        main_window._preview_fps_sec_last_fire = now
        return
    elapsed = now - last
    main_window._preview_fps_sec_last_fire = now
    n = int(getattr(main_window, "_preview_fps_sec_frames", 0))
    main_window._preview_fps_sec_frames = 0

    vp = main_window.video_processor
    active = (
        getattr(main_window, "_playback_preview_fps_active", False)
        and vp.processing
        and vp.file_type in ("video", "webcam", "screen")
    )
    if n == 0 and not active:
        return
    avg = (float(n) / elapsed) if elapsed > 1e-6 else 0.0
    inst_text = f"{avg:.1f} FPS" if n > 0 else "0 FPS"
    _set_preview_fps_label(main_window, inst_text, now)


def record_preview_frame_tick(main_window: "MainWindow") -> None:
    """
    Count each preview redraw; the first-line FPS label is updated once per second
    in on_preview_fps_second_tick with the average over that second.
    Session-average line counts only frames after _SESSION_FPS_WARMUP_SEC from Play.
    """
    now = time.perf_counter()
    main_window._preview_fps_last_tick = now
    main_window._preview_fps_sec_frames = int(
        getattr(main_window, "_preview_fps_sec_frames", 0)
    ) + 1

    vp = main_window.video_processor
    active = (
        getattr(main_window, "_playback_preview_fps_active", False)
        and vp.processing
        and vp.file_type in ("video", "webcam", "screen")
    )
    if active and now >= float(
        getattr(main_window, "_playback_session_warmup_until", 0.0)
    ):
        if getattr(main_window, "_playback_session_fps_measure_t0", None) is None:
            main_window._playback_session_fps_measure_t0 = now
        main_window._playback_session_fps_frames = int(
            getattr(main_window, "_playback_session_fps_frames", 0)
        ) + 1


def on_pipeline_profile_display_mode_changed(
    main_window: "MainWindow", new_value: object
) -> None:
    """Combobox: keep legacy overlay/dock bools in sync and refresh profile UI."""
    from app.ui.widgets.actions import pipeline_profile_actions as ppa

    ppa.sync_legacy_profile_bools_from_mode(main_window.control, str(new_value))
    update_pipeline_profile_overlay(main_window, None)
    update_preview_active_settings_overlay(main_window)


def cycle_pipeline_profile_display_mode(main_window: "MainWindow") -> None:
    """Shortcut (F5): cycle Off → preview → dock → both → Off."""
    from app.ui.widgets.actions import pipeline_profile_actions as ppa

    pm = main_window.parameter_widgets.get("PipelineProfileDisplayModeSelection")
    if pm is None or not pm.isEnabled():
        return
    modes = list(ppa.PIPELINE_PROFILE_DISPLAY_MODES)
    try:
        i = modes.index(pm.currentText())
    except ValueError:
        i = 0
    nxt = modes[(i + 1) % len(modes)]
    pm.blockSignals(True)
    pm.set_value(nxt)
    pm.blockSignals(False)
    on_pipeline_profile_display_mode_changed(main_window, nxt)


def on_pipeline_profile_global_mean_column_toggle(
    main_window: "MainWindow", _value: object
) -> None:
    """Reformat overlay/dock from cached per-thread display (no new frame needed)."""
    from app.ui.widgets.actions import pipeline_profile_actions as ppa

    overlay_on = bool(
        main_window.control.get("PipelineProfileOverlayEnableToggle", False)
    )
    dock_on = bool(main_window.control.get("PipelineProfileDockEnableToggle", False))
    if not overlay_on and not dock_on:
        return
    hdr = getattr(main_window, "_pipeline_profile_last_overlay_headers", None) or []
    text = ppa.aggregate_rows_for_display(
        main_window, [], None, header_lines=list(hdr) if hdr else None
    )
    lbl = main_window.previewPipelineProfileLabel
    dock_te = getattr(main_window, "pipelineProfileDockTextEdit", None)
    if overlay_on:
        lbl.setText(text)
        lbl.adjustSize()
    if dock_on and dock_te is not None:
        dock_te.setPlainText(text)
    position_preview_overlay_labels(main_window)


def update_pipeline_profile_overlay(
    main_window: "MainWindow", profile_payload: object | None
) -> None:
    """Show aggregated pipeline timings when overlay and/or dock toggle is on."""
    from app.ui.widgets.actions import pipeline_profile_actions as ppa

    overlay_on = bool(
        main_window.control.get("PipelineProfileOverlayEnableToggle", False)
    )
    dock_on = bool(main_window.control.get("PipelineProfileDockEnableToggle", False))
    lbl = main_window.previewPipelineProfileLabel
    dock = getattr(main_window, "pipelineProfileDock", None)
    dock_te = getattr(main_window, "pipelineProfileDockTextEdit", None)

    if not overlay_on and not dock_on:
        lbl.setVisible(False)
        if dock is not None:
            dock.setVisible(False)
        return

    if overlay_on:
        lbl.setVisible(True)
    else:
        lbl.setVisible(False)
    if dock is not None:
        dock.setVisible(bool(dock_on))

    if profile_payload is None:
        vp = getattr(main_window, "video_processor", None)
        if vp is not None and vp.processing:
            return
        idle_text = "Profile: —"
        if overlay_on:
            lbl.setText(idle_text)
            lbl.adjustSize()
        if dock_on and dock_te is not None:
            dock_te.setPlainText(idle_text)
        position_preview_overlay_labels(main_window)
        return
    rows = ppa.flatten_pipeline_profile_payload(
        profile_payload if isinstance(profile_payload, dict) else None
    )
    wt = (
        profile_payload.get("worker_thread")
        if isinstance(profile_payload, dict)
        else None
    )
    header_lines: list[str] = []
    vp_ov = getattr(main_window, "video_processor", None)
    if vp_ov is not None:
        fq = getattr(vp_ov, "frame_queue", None)
        if fq is not None:
            try:
                header_lines.append(
                    f"Queue (live): {fq.qsize()}/{fq.maxsize}"
                )
            except (TypeError, ValueError, AttributeError):
                pass
    if isinstance(profile_payload, dict):
        qe = profile_payload.get("frame_queue_depth_at_emit")
        qm = profile_payload.get("frame_queue_max")
        if qe is not None and qm is not None:
            try:
                header_lines.append(
                    f"Queue (at emit): {int(qe)}/{int(qm)}"
                )
            except (TypeError, ValueError):
                pass
        fn = profile_payload.get("frame_number")
        if fn is not None and wt:
            header_lines.append(f"Profile frame: {fn} · {wt}")
        px_list = profile_payload.get("inswapper_profile_face_px_list")
        auto_res = bool(
            profile_payload.get("inswapper_profile_auto_resolution", False)
        )
        if auto_res and isinstance(px_list, list) and px_list:
            try:
                parts = " + ".join(str(int(x)) for x in px_list)
            except (TypeError, ValueError):
                parts = "?"
            header_lines.append(
                f"Resolución Inswapper128 (auto): {parts} px"
            )
    main_window._pipeline_profile_last_overlay_headers = list(header_lines)
    text = ppa.aggregate_rows_for_display(
        main_window, rows, wt, header_lines=header_lines or None
    )
    if rows and isinstance(profile_payload, dict):
        ppa.append_pipeline_profile_session_sample(main_window, profile_payload, rows)
    if overlay_on:
        lbl.setText(text)
        lbl.adjustSize()
    if dock_on and dock_te is not None:
        dock_te.setPlainText(text)
    position_preview_overlay_labels(main_window)


def refresh_preview_fps_stale(main_window: "MainWindow") -> None:
    """If preview is idle (not playing), fade the first line to — after no redraws."""
    if main_window._preview_fps_last_tick == 0.0:
        return
    vp = main_window.video_processor
    active = (
        getattr(main_window, "_playback_preview_fps_active", False)
        and vp.processing
        and vp.file_type in ("video", "webcam", "screen")
    )
    if active:
        return
    if time.perf_counter() - main_window._preview_fps_last_tick > _PREVIEW_FPS_STALE_SEC:
        now = time.perf_counter()
        _set_preview_fps_label(main_window, "— FPS", now)


def fit_image_to_view(
    main_window: "MainWindow", scene_item: QtWidgets.QGraphicsItem, scene_rect
):
    """Reset the view and fit the image to the view, keeping the aspect ratio."""
    setattr(main_window, "_graphics_view_keep_transform_on_resize", False)
    graphicsViewFrame = main_window.graphicsViewFrame
    # Reset the transform and set the scene rectangle
    graphicsViewFrame.resetTransform()
    graphicsViewFrame.setSceneRect(scene_rect)
    # Fit the image to the view, keeping the aspect ratio
    graphicsViewFrame.fitInView(scene_item, QtCore.Qt.AspectRatioMode.KeepAspectRatio)
