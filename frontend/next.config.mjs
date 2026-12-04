/** @type {import('next').NextConfig} */
const nextConfig = {
  transpilePackages: ['maplibre-gl'],

  // The cockpit is the only surface — localhost:3000 must land on it.
  // A config-level 308 issues a true server redirect (clean for browsers,
  // bookmarks, and non-browser clients alike). The root page.tsx keeps a
  // `redirect('/swarm')` as a belt-and-suspenders for the RSC path.
  async redirects() {
    return [{ source: '/', destination: '/swarm', permanent: true }];
  },
};

export default nextConfig;
