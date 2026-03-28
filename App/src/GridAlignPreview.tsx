import { convertFileSrc, isTauri } from "@tauri-apps/api/core";
import { useCallback, useEffect, useRef, useState } from "react";

type GridAlignPreviewProps = {
  filePath: string;
  tilePx: number;
  offsetX: number;
  offsetY: number;
  /** Click on the image snaps grid phase so a vertical/horizontal line passes through that pixel. */
  onAlignClick?: (offsetX: number, offsetY: number) => void;
};

/**
 * Draws the screenshot with an overlay grid so the user can match cell size and phase
 * before analysis (handles zoom / arbitrary scale).
 */
export function GridAlignPreview({
  filePath,
  tilePx,
  offsetX,
  offsetY,
  onAlignClick,
}: GridAlignPreviewProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const naturalRef = useRef({ w: 0, h: 0 });
  const [hint, setHint] = useState("");

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return;
    }

    const trimmed = filePath.trim();
    if (!trimmed) {
      canvas.width = 0;
      canvas.height = 0;
      naturalRef.current = { w: 0, h: 0 };
      setHint("");
      return;
    }

    if (!isTauri()) {
      canvas.width = 0;
      canvas.height = 0;
      naturalRef.current = { w: 0, h: 0 };
      setHint("Grid preview needs the desktop app (local file access). Values still apply to analysis.");
      return;
    }

    setHint("");
    let cancelled = false;
    const img = new Image();
    img.decoding = "async";
    // Tauri asset protocol expects a normalized path; mixed slashes can break loads on Windows.
    const normalized = trimmed.replace(/\\/g, "/");
    img.src = convertFileSrc(normalized);

    img.onload = (): void => {
      if (cancelled) {
        return;
      }
      naturalRef.current = { w: img.naturalWidth, h: img.naturalHeight };
      const maxW = 640;
      const scale = Math.min(1, maxW / Math.max(1, img.naturalWidth));
      const dw = Math.max(1, Math.round(img.naturalWidth * scale));
      const dh = Math.max(1, Math.round(img.naturalHeight * scale));
      canvas.width = dw;
      canvas.height = dh;
      ctx.drawImage(img, 0, 0, dw, dh);

      const tp = Math.max(1, tilePx * scale);
      const mod = (n: number, m: number): number => ((n % m) + m) % m;
      const ox = mod(offsetX, Math.max(1, tilePx)) * scale;
      const oy = mod(offsetY, Math.max(1, tilePx)) * scale;
      ctx.strokeStyle = "rgba(230, 45, 45, 0.92)";
      ctx.lineWidth = Math.max(1.5, scale * 1.5);
      for (let x = ox; x <= dw + 0.5; x += tp) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, dh);
        ctx.stroke();
      }
      for (let y = oy; y <= dh + 0.5; y += tp) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(dw, y);
        ctx.stroke();
      }
    };

    img.onerror = (): void => {
      if (!cancelled) {
        canvas.width = 0;
        canvas.height = 0;
        naturalRef.current = { w: 0, h: 0 };
        setHint("Could not load image for preview.");
      }
    };

    return () => {
      cancelled = true;
    };
  }, [filePath, tilePx, offsetX, offsetY]);

  const handlePointerDown = useCallback(
    (event: React.PointerEvent<HTMLCanvasElement>): void => {
      if (!onAlignClick || !isTauri()) {
        return;
      }
      const canvas = canvasRef.current;
      if (!canvas || canvas.width < 2 || naturalRef.current.w < 1) {
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / Math.max(rect.width, 1e-6);
      const scaleY = canvas.height / Math.max(rect.height, 1e-6);
      const cx = (event.clientX - rect.left) * scaleX;
      const cy = (event.clientY - rect.top) * scaleY;
      const { w: nw, h: nh } = naturalRef.current;
      const ix = Math.floor((cx / canvas.width) * nw);
      const iy = Math.floor((cy / canvas.height) * nh);
      const tp = Math.max(1, Math.round(tilePx));
      const newOx = ((ix % tp) + tp) % tp;
      const newOy = ((iy % tp) + tp) % tp;
      onAlignClick(newOx, newOy);
    },
    [onAlignClick, tilePx],
  );

  if (!filePath.trim()) {
    return <p className="meta grid-align-hint">Select a screenshot to preview the grid overlay.</p>;
  }

  const canClick = Boolean(onAlignClick && isTauri());

  return (
    <div className="grid-align-preview">
      {hint ? <p className="meta grid-align-hint">{hint}</p> : null}
      {!hint && canClick ? (
        <p className="meta grid-align-hint grid-align-click-hint">
          Click the map to snap grid lines through that point (adjust phase).
        </p>
      ) : null}
      <canvas
        ref={canvasRef}
        className={`grid-align-canvas${canClick ? " grid-align-canvas-clickable" : ""}`}
        onPointerDown={canClick ? handlePointerDown : undefined}
      />
    </div>
  );
}
