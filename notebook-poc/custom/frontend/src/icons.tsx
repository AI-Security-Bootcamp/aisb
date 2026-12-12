// A handful of inline SVG icons (24x24 stroke icons), so the UI needs no icon font.

const PATHS: Record<string, string> = {
  play: "M7 4.5v15l12-7.5z",
  stop: "M6.5 6.5h11v11h-11z",
  plus: "M12 5v14M5 12h14",
  trash: "M4 7h16M10 11v6M14 11v6M6 7l1 12h10l1-12M9 7V4h6v3",
  up: "M12 19V5M6 11l6-6 6 6",
  down: "M12 5v14M6 13l6 6 6-6",
  check: "M5 12.5l4.5 4.5L19 7.5",
  x: "M6 6l12 12M18 6L6 18",
  eye: "M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7-10-7-10-7zM12 15a3 3 0 100-6 3 3 0 000 6z",
  restart: "M4 12a8 8 0 1 0 2.6-5.9M4 4v4.5h4.5",
  sparkle: "M12 3l1.9 5.6L19.5 10.5 13.9 12.4 12 18l-1.9-5.6L4.5 10.5l5.6-1.9zM19 16l.7 2.3L22 19l-2.3.7L19 22l-.7-2.3L16 19l2.3-.7z",
  send: "M4 12l16-8-6 16-3-6.5z",
  undo: "M9 6L4 11l5 5M4 11h10.5a4.5 4.5 0 0 1 0 9H11",
  circle: "M12 5.5a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13z",
  dot: "M12 7a5 5 0 1 0 0 10 5 5 0 0 0 0-10z",
  redo: "M15 6l5 5-5 5M20 11H9.5a4.5 4.5 0 0 0 0 9H13",
  more: "M6.5 12a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0zM13.5 12a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0zM20.5 12a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0z",
  lightbulb: "M9 18h6M10 21h4M8.5 14.5a6 6 0 1 1 7 0c-.6.5-1 1.2-1 2V17h-5v-.5c0-.8-.4-1.500-1-2z",
  diff: "M8 3v12M5 12l3 3 3-3M16 21V9M13 12l3-3 3 3",
  pencil: "M4 20l4-1L19 8l-3-3L5 16zM14 7l3 3",
  panel: "M3 5h18v14H3zM15 5v14",
  chevron: "M9 6l6 6-6 6",
  playAll: "M4 5v14l9-7zM13 5v14l9-7z",
};

export function Icon({ name, size = 16, filled = false }: { name: keyof typeof PATHS | string; size?: number; filled?: boolean }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill={filled ? "currentColor" : "none"}
      stroke="currentColor"
      strokeWidth={filled ? 0 : 1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d={PATHS[name]} />
    </svg>
  );
}
