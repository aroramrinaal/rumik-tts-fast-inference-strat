import type { Metadata, Viewport } from "next";
import "./globals.css";

// viewport-fit=cover makes env(safe-area-inset-*) non-zero on notched phones.
export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#000000",
};

export const metadata: Metadata = {
  title: "Rumik — Fast text to speech",
  description: "Generate speech on an H100 and measure the complete inference pipeline.",
  authors: [{ name: "Mrinaal Arora", url: "https://x.com/arora_mrinaal" }],
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
