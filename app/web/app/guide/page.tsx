import type { Metadata } from "next";
import "../guide.css";
import GuideGate from "./gate";

export const metadata: Metadata = { title: "Huquqim AI · Guide" };

export default function GuidePage() {
  return <GuideGate />;
}
