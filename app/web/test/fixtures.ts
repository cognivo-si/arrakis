/// <reference types="vite/client" />
import { isErrorResponse, isGuideResponse, type ErrorResponse, type GuideResponse } from "../lib/api";

export const fixtureFiles = import.meta.glob<unknown>("./fixtures/*.json", { eager: true, import: "default" });

export function guideTurns(name: string): GuideResponse[] {
  const turns = fixtureFiles[`./fixtures/${name}.json`];
  if (!Array.isArray(turns) || !turns.length || !turns.every(isGuideResponse)) {
    throw new Error(`Invalid guide fixture: ${name}`);
  }
  return turns;
}

export function guideTurn(name: string, index = 0): GuideResponse {
  const result = guideTurns(name)[index];
  if (!result) throw new Error(`Missing guide fixture turn: ${name} ${index}`);
  return result;
}

export function resetFixture(): ErrorResponse {
  const turns = fixtureFiles["./fixtures/state_reset.json"];
  const first: unknown = Array.isArray(turns) ? turns[0] : undefined;
  if (!isErrorResponse(first)) throw new Error("Invalid state reset fixture");
  return first;
}
