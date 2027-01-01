import { useEffect } from "react";
import { useInspectorStore } from "../store/useInspectorStore";
import { Filmstrip } from "./Filmstrip";

export function TimelineDock() {
  const metadata = useInspectorStore((state) => state.metadata);
  const step = useInspectorStore((state) => state.step);
  const setStep = useInspectorStore((state) => state.setStep);
  const playing = useInspectorStore((state) => state.playing);
  const setPlaying = useInspectorStore((state) => state.setPlaying);
  const togglePlaying = useInspectorStore((state) => state.togglePlaying);
  const playbackSpeed = useInspectorStore((state) => state.playbackSpeed);
  const setPlaybackSpeed = useInspectorStore((state) => state.setPlaybackSpeed);

  const maxStep = metadata ? Math.max(0, metadata.total_steps - 1) : 0;

  useEffect(() => {
    if (!playing || !metadata) return;
    if (useInspectorStore.getState().step >= maxStep) {
      setPlaying(false);
      return;
    }
    const stepMs = 160 / Math.max(0.1, playbackSpeed);
    let lastTime = performance.now();
    let carryMs = 0;
    const handle = window.setInterval(() => {
      const now = performance.now();
      carryMs += Math.min(250, Math.max(0, now - lastTime));
      lastTime = now;
      const advance = Math.floor(carryMs / stepMs);
      if (advance <= 0) return;
      carryMs -= advance * stepMs;
      const state = useInspectorStore.getState();
      if (state.step >= maxStep) {
        state.setPlaying(false);
        return;
      }
      const nextStep = Math.min(maxStep, state.step + advance);
      state.setStep(nextStep);
      if (nextStep >= maxStep) {
        state.setPlaying(false);
      }
    }, Math.min(16, Math.max(8, Math.floor(stepMs / 2))));
    return () => window.clearInterval(handle);
  }, [playing, metadata, maxStep, playbackSpeed, setPlaying]);

  if (!metadata) {
    return (
      <div className="timeline-card glass">
        <div className="empty-card">
          Abra um episódio Harvest ou uma partida Self-Play para ativar o filmstrip temporal.
        </div>
      </div>
    );
  }

  return (
    <Filmstrip
      data={{
        total_steps: metadata.total_steps,
        phase_history: metadata.phase_history,
        value_history: metadata.value_history,
        volume_history: metadata.volume_history,
        compliance_history: metadata.compliance_history,
        refutation_steps: metadata.refutation_steps,
      }}
      step={step}
      playing={playing}
      speed={playbackSpeed}
      onStep={(value) => {
        setPlaying(false);
        setStep(value);
      }}
      onTogglePlay={togglePlaying}
      onSpeed={setPlaybackSpeed}
    />
  );
}
