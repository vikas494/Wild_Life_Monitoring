/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        canopy: {
          950: "#070d0c",
          900: "#0b1412",
          800: "#12211e",
          700: "#1b332e",
          500: "#10b981",
          400: "#34d399",
        },
      },
    },
  },
  plugins: [],
};
