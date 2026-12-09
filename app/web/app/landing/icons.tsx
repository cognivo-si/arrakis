import type { SVGProps } from "react";

type Icon = SVGProps<SVGSVGElement>;

function Stroke({ children, ...props }: Icon) {
  return (
    <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" strokeWidth="1.75"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false" {...props}>
      {children}
    </svg>
  );
}

export const CheckIcon = (p: Icon) => <Stroke {...p}><path d="m5 12.5 4.5 4.5L19 7.5" /></Stroke>;
export const SourceIcon = (p: Icon) => (
  <Stroke {...p}><path d="M7 3.5h7l4 4V20a.5.5 0 0 1-.5.5h-10A.5.5 0 0 1 7 20z" /><path d="M14 3.5V8h4M10 12h5M10 15.5h5" /></Stroke>
);
export const QuestionIcon = (p: Icon) => (
  <Stroke {...p}><circle cx="12" cy="12" r="8.5" /><path d="M9.6 9.4a2.5 2.5 0 1 1 3.4 2.3c-.6.3-1 .8-1 1.5v.3M12 16.6v.1" /></Stroke>
);
export const PersonIcon = (p: Icon) => (
  <Stroke {...p}><circle cx="12" cy="8" r="3.5" /><path d="M5 20c.8-3.6 3.6-5.5 7-5.5s6.2 1.9 7 5.5" /></Stroke>
);
export const LockIcon = (p: Icon) => (
  <Stroke {...p}><rect x="5" y="10.5" width="14" height="10" rx="2" /><path d="M8.5 10.5V8a3.5 3.5 0 0 1 7 0v2.5" /></Stroke>
);
export const PlusIcon = (p: Icon) => <Stroke {...p}><path d="M12 5v14M5 12h14" /></Stroke>;
export const SettingsIcon = (p: Icon) => (
  <Stroke {...p}><path d="M4 7h9M17 7h3M4 17h3M11 17h9" /><circle cx="15" cy="7" r="2" /><circle cx="9" cy="17" r="2" /></Stroke>
);
export const SignOutIcon = (p: Icon) => (
  <Stroke {...p}><path d="M14 4h4a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-4M10 16l-4-4 4-4M6 12h10" /></Stroke>
);
export const CloseIcon = (p: Icon) => <Stroke {...p}><path d="M6 6l12 12M18 6 6 18" /></Stroke>;
export const ChevronIcon = (p: Icon) => <Stroke {...p}><path d="m6 9 6 6 6-6" /></Stroke>;
export const ExternalIcon = (p: Icon) => <Stroke {...p}><path d="M8 16 16 8M9.5 8H16v6.5" /></Stroke>;
export const MailIcon = (p: Icon) => (
  <Stroke {...p}><rect x="3.5" y="5.5" width="17" height="13" rx="2" /><path d="m4 7 8 6 8-6" /></Stroke>
);
export const EyeIcon = (p: Icon) => (
  <Stroke {...p}><path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z" /><circle cx="12" cy="12" r="3" /></Stroke>
);
export const EyeOffIcon = (p: Icon) => (
  <Stroke {...p}><path d="M10.6 5.6A9 9 0 0 1 12 5.5c6 0 9.5 6.5 9.5 6.5a16 16 0 0 1-2.6 3.4M6.6 6.6C4 8.3 2.5 12 2.5 12S6 18.5 12 18.5a9 9 0 0 0 5.4-1.8M4 4l16 16" /><path d="M9.9 9.9a3 3 0 0 0 4.2 4.2" /></Stroke>
);
export const BackIcon = (p: Icon) => <Stroke {...p}><path d="M19 12H5M11 6l-6 6 6 6" /></Stroke>;

export function GoogleMark(props: Icon) {
  return (
    <svg viewBox="0 0 48 48" width="20" height="20" aria-hidden="true" focusable="false" {...props}>
      <path fill="#EA4335" d="M24 9.5c3.5 0 6.6 1.2 9.1 3.6l6.8-6.8C35.8 2.4 30.3 0 24 0 14.6 0 6.6 5.4 2.6 13.2l7.9 6.2C12.4 13.6 17.7 9.5 24 9.5z" />
      <path fill="#4285F4" d="M46.1 24.5c0-1.6-.1-3.1-.4-4.5H24v9h12.4c-.5 2.9-2.2 5.3-4.6 6.9l7.4 5.7c4.3-4 6.9-9.9 6.9-17.1z" />
      <path fill="#FBBC05" d="M10.5 28.6c-.5-1.4-.8-3-.8-4.6s.3-3.2.8-4.6l-7.9-6.2C.9 16.6 0 20.2 0 24s.9 7.4 2.6 10.8l7.9-6.2z" />
      <path fill="#34A853" d="M24 48c6.5 0 11.9-2.1 15.9-5.8l-7.4-5.7c-2.1 1.4-4.8 2.3-8.5 2.3-6.3 0-11.6-4.1-13.5-9.8l-7.9 6.2C6.6 42.6 14.6 48 24 48z" />
    </svg>
  );
}
