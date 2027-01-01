import DashboardClient from "./DashboardClient";

export const metadata = {
  title: "Live dashboard",
  description:
    "Live call log: condition, red-flag status, sources, retrieval score, grounding check, fallback and speech adapter.",
};

export default function DashboardPage() {
  return <DashboardClient />;
}
