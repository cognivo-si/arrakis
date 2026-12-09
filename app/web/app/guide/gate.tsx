"use client";

import { useEffect, useState } from "react";
import { dictionaries } from "../../lib/locale";
import { loadMe, signOut, type Me } from "../../lib/session";
import Guide from "./guide";

type Navigate = (url: string) => void;
const browserNavigate: Navigate = (url) => window.location.assign(url);

type Marker = "failed" | "ok" | null;

// GuideGate checks the API session before showing the guide. When sign-in is required and the
// person is signed out it shows the sign-in page. Right after a Google callback a failed attempt
// says so, and a successful one the browser didn't keep explains why instead of looping.
export default function GuideGate({ navigate = browserNavigate }: { navigate?: Navigate }) {
  const [me, setMe] = useState<Me | null | undefined>(undefined);
  const [marker, setMarker] = useState<Marker>(null);

  useEffect(() => {
    const value = new URLSearchParams(window.location.search).get("sign_in");
    if (value === "failed" || value === "ok") {
      setMarker(value);
      // Drop the marker so a reload tries again.
      window.history.replaceState(null, "", window.location.pathname);
    }
    const controller = new AbortController();
    void loadMe(controller.signal).then((value) => {
      if (!controller.signal.aborted) setMe(value);
    });
    return () => controller.abort();
  }, []);

  const needsSignIn = me?.sign_in === "required" && me.user === null;

  if (me === undefined) {
    return <p className="gate-status" role="status">{dictionaries.uz_latn.copy.checkingSignIn}</p>;
  }
  if (needsSignIn) {
    return <Guide signIn={marker === "failed" ? "failed" : marker === "ok" ? "blocked" : "ready"} methods={me.methods}
      onSignedIn={(user) => setMe({ ...me, user })} />;
  }
  const user = me?.user ?? null;
  return <Guide account={user} onSignOut={user ? async () => {
    await signOut();
    navigate("/");
  } : undefined} />;
}
