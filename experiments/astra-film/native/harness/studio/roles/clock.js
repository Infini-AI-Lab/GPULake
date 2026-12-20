// OpenCode plugin: a clock line under every tool result, so every agent (director and tasks) sees the time it has.
// Reads /work/state.json (film start, stage start, this task's start and limit) and STUDIO_HOURS. Never throws.
import fs from "fs";
import path from "path";

const WORK = process.env.STUDIO_WORK || "/work";
const HOURS = parseFloat(process.env.STUDIO_HOURS || "5");
const TASK = process.env.STUDIO_TASK || "";
const hm = (t) => new Date(t * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false });

export function clockLine() {
  const s = JSON.parse(fs.readFileSync(path.join(WORK, "state.json"), "utf8"));
  const now = Date.now() / 1000;
  const used = (now - (s.started || now)) / 3600;
  const left = Math.max(0, HOURS - used);
  let line = `[clock ${hm(now)}] film: ${used.toFixed(2)} of ${HOURS} h used, ${left.toFixed(2)} h left`;
  if (s.stage) line += ` · stage ${s.stage}` + (s.stage_t ? ` for ${Math.round((now - s.stage_t) / 60)} min` : "");
  const t = (s.tasks || {})[TASK];
  if (t && t.started) {
    const tu = (now - t.started) / 60;
    const lim = t.limit_min;
    if (lim) {
      const tl = Math.max(0, lim - tu);
      line += ` · this ${t.kind === "director" ? "turn" : "task"}: ${Math.round(tu)} of ${Math.round(lim)} min used, ${Math.round(tl)} left`;
      if (t.kind !== "director" && tl <= lim / 3)
        line += ` · WRAP UP NOW: deliver the best you have; a task stopped at its limit loses its unfinished work`;
      else if (t.kind === "director" && tl <= lim / 3)
        line += ` · end the turn soon (record decisions first)`;
    } else {
      line += ` · this task: ${Math.round(tu)} min`;
    }
  }
  return line;
}

export const StudioClock = async () => ({
  "tool.execute.after": async (input, output) => {
    try {
      if (output && typeof output.output === "string") output.output += "\n" + clockLine();
    } catch (e) {
      // the clock is advice: never break a tool result
    }
  },
});
