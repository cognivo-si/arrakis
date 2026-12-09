import { answerMode } from "../lib/flags";
import Landing from "./landing/landing";
import "./landing/landing.css";

export default function Home() {
  return <Landing mode={answerMode()} />;
}
