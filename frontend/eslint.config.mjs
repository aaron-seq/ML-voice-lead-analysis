// ESLint flat config.
//
// Next 16 removed the `next lint` command and ESLint 10 dropped .eslintrc, so
// linting runs `eslint .` against this file.
//
// `eslint-config-next` is not used: it brings in eslint-plugin-react, which does
// not support ESLint 10 (7.37.5 allows ^9.7 at most). The Next rules come from
// @next/eslint-plugin-next directly. Nothing checks React hook dependencies.
import nextPlugin from '@next/eslint-plugin-next';
import tseslint from 'typescript-eslint';

export default tseslint.config(
  { ignores: ['.next/**', 'node_modules/**', 'out/**', 'next-env.d.ts'] },

  ...tseslint.configs.recommended,

  {
    plugins: { '@next/next': nextPlugin },
    rules: {
      ...nextPlugin.configs.recommended.rules,
      ...nextPlugin.configs['core-web-vitals'].rules,
    },
  },

  {
    // The dashboard is a pure API client; `any` is never needed to talk to a
    // typed client, so this stays an error rather than a warning.
    rules: {
      '@typescript-eslint/no-explicit-any': 'error',
      '@typescript-eslint/no-unused-vars': [
        'error',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_' },
      ],
    },
  },
);
