/**
 * Streaming text-to-speech for reactive answers (spec §3.8).
 *
 * The answer arrives as token fragments. Waiting for the whole thing before
 * speaking would add the full generation time to a turn that is already
 * latency-critical, so this buffers just far enough to reach a sentence
 * boundary and speaks that while the rest is still arriving.
 */

const SENTENCE_END = /[.!?…]["')\]]?\s/;
/** Don't sit on a long clause forever waiting for punctuation that never comes. */
const MAX_PENDING_CHARS = 140;

export class StreamingSpeaker {
  private pending = "";
  private speaking = false;

  get supported(): boolean {
    return typeof window !== "undefined" && "speechSynthesis" in window;
  }

  /** Feed a fragment as it streams in; speaks whole sentences as they complete. */
  push(fragment: string): void {
    this.pending += fragment;
    for (;;) {
      const chunk = this.takeSpeakableChunk();
      if (!chunk) break;
      this.speak(chunk);
    }
  }

  /** Answer finished — say whatever is left, even without terminal punctuation. */
  flush(): void {
    const rest = this.pending.trim();
    this.pending = "";
    if (rest) this.speak(rest);
  }

  /** Barge-in: drop anything queued or in progress. */
  cancel(): void {
    this.pending = "";
    this.speaking = false;
    if (this.supported) window.speechSynthesis.cancel();
  }

  get isSpeaking(): boolean {
    return this.speaking;
  }

  private takeSpeakableChunk(): string | null {
    const match = SENTENCE_END.exec(this.pending);
    if (match) {
      const end = match.index + match[0].length;
      const chunk = this.pending.slice(0, end).trim();
      this.pending = this.pending.slice(end);
      return chunk || null;
    }
    if (this.pending.length > MAX_PENDING_CHARS) {
      // Break at the last space so we don't slice a word in half.
      const cut = this.pending.lastIndexOf(" ", MAX_PENDING_CHARS);
      if (cut > 0) {
        const chunk = this.pending.slice(0, cut).trim();
        this.pending = this.pending.slice(cut);
        return chunk || null;
      }
    }
    return null;
  }

  private speak(text: string): void {
    if (!this.supported) return;
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.05;
    this.speaking = true;
    utterance.onend = () => {
      if (!window.speechSynthesis.pending && !window.speechSynthesis.speaking) {
        this.speaking = false;
      }
    };
    window.speechSynthesis.speak(utterance);
  }
}
