// Ambient declarations for side-effect asset imports.
// TypeScript 6 no longer implicitly declares non-code side-effect imports
// (e.g. `import "maplibre-gl/dist/maplibre-gl.css"`), so declare them here.
declare module '*.css';
