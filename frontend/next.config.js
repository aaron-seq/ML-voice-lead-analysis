// Where to send /api requests, for a browser that can reach only this server, as
// in a Codespace. Set NEXT_PUBLIC_API_URL to an empty string as well.
const proxied = process.env.API_PROXY_URL;

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  // Without both of these `next dev` writes an AGENTS.md here.
  agentRules: false,
  experimental: { agentUpgrade: false },
  // `next dev` refuses other origins than localhost, and a Codespace has its own.
  allowedDevOrigins: ['*.app.github.dev'],
  rewrites: async () =>
    proxied ? [{ source: '/api/:path*', destination: `${proxied}/api/:path*` }] : [],
  // The dashboard is a pure API client; no server-side data fetching, so it
  // can be deployed as a static export or behind any Node host.
  //
  // No `eslint` key: Next 16 removed `next lint`, so the option is rejected as
  // unrecognised and only produced a warning on every build. Linting is now
  // `npm run lint` against eslint.config.mjs, which sets its own scope.
};

module.exports = nextConfig;
