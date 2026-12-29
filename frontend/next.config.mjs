import { PHASE_DEVELOPMENT_SERVER } from "next/constants.js";

export default function config(phase) {
  return {
    reactStrictMode: true,
    output: "standalone",
    poweredByHeader: false,
    // In production the proxy sends /api to the backend. `npm run dev` does it here.
    ...(phase === PHASE_DEVELOPMENT_SERVER && {
      rewrites: async () => [
        { source: "/api/:path*", destination: `${process.env.API_URL || "http://localhost:8000"}/api/:path*` },
      ],
    }),
  };
}
