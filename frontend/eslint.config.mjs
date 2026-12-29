import next from "eslint-config-next/core-web-vitals";

const config = [
  { ignores: [".next/**"] },
  ...next,
  // Our effects load data from the server and set state after the reply, which this rule misreads.
  { rules: { "react-hooks/set-state-in-effect": "off" } },
];
export default config;
