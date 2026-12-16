// ESLint runs inside pre-commit's isolated Node environment, so keep this
// configuration dependency-free and explicit about the repository's modules.
export default [
  {
    files: ["eslint.config.mjs", "bindings/typescript/**/*.js", "docs/astro-site/**/*.mjs"],
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "module",
    },
    rules: {
      "constructor-super": "error",
      "for-direction": "error",
      "no-async-promise-executor": "error",
      "no-constant-condition": "error",
      "no-dupe-args": "error",
      "no-dupe-class-members": "error",
      "no-dupe-keys": "error",
      "no-duplicate-case": "error",
      "no-func-assign": "error",
      "no-import-assign": "error",
      "no-loss-of-precision": "error",
      "no-redeclare": "error",
      "no-sparse-arrays": "error",
      "no-this-before-super": "error",
      "no-undef": "error",
      "no-unreachable": "error",
      "no-unsafe-finally": "error",
      "no-unused-vars": "error",
      "use-isnan": "error",
      "valid-typeof": "error",
    },
  },
  {
    files: ["bindings/typescript/**/*.js"],
    languageOptions: { globals: { process: "readonly" } },
  },
  {
    files: ["docs/astro-site/scripts/**/*.mjs"],
    languageOptions: { globals: { console: "readonly" } },
  },
];
