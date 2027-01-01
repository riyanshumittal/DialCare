import PhoneConsole from "@/components/PhoneConsole";
import styles from "./page.module.css";

export default function HomePage() {
  return (
    <main className={styles.main}>
      <section className={styles.intro}>
        <div>
          <p className="eyebrow">Voice-first first aid · For low-internet India</p>
          <h1 className={styles.title}>
            First aid,
            <br />
            <span className={styles.titleAccent}>by voice.</span>
          </h1>
        </div>
        <p className={styles.lede}>
          A phone-style keypad for spoken first aid guidance — designed to speak the
          caller&apos;s language, escalate emergencies to <strong>108</strong> or{" "}
          <strong>112</strong>, and never guess.
          <span className={styles.ledeNote}>
            Phase 4 preview: call flow, mock speech, red-flag escalation, official-source
            retrieval, grounded answers with a grounding check, and safe localized fallbacks
            are live. Bhashini speech and live microphone capture arrive in later phases.
          </span>
        </p>
      </section>

      <PhoneConsole />
    </main>
  );
}
