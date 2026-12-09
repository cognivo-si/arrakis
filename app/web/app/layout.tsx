import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./base.css";

export const metadata: Metadata = { title: "Huquqim AI by Cognivo Inc." };

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="uz-Latn">
      <body>{children}</body>
    </html>
  );
}
