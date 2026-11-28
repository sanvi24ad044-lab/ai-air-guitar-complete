export const BEGINNER_LESSONS = [
  {
    id: 1,
    title: 'Lesson 1: Your First Strum (E Minor)',
    instruction: 'Hold up 1 finger on your left hand to select E Minor, then swipe your right index finger downward across all 6 glowing strings 4 times.',
    targetSequence: ['E_MIN', 'E_MIN', 'E_MIN', 'E_MIN'],
    tip: 'Keep your right hand relaxed—smooth downward swipes sound like an acoustic pick!'
  },
  {
    id: 2,
    title: 'Lesson 2: Switching Chords (Em → Am)',
    instruction: 'Play E Minor (1 finger) twice, then switch to A Minor (2 fingers) and strum twice.',
    targetSequence: ['E_MIN', 'E_MIN', 'A_MIN', 'A_MIN'],
    tip: 'Shape your left hand before your right hand crosses the strings.'
  },
  {
    id: 3,
    title: 'Lesson 3: Classic Pop Trio (C → G → Am)',
    instruction: 'Strum C Major (4 fingers), then G Major (3 fingers), then A Minor (2 fingers) twice.',
    targetSequence: ['C_MAJ', 'G_MAJ', 'A_MIN', 'A_MIN'],
    tip: 'Watch the color of the holographic strings shift as you change chords!'
  },
  {
    id: 4,
    title: 'Lesson 4: Full Bollywood / Pop Loop (Am → F → C → G)',
    instruction: 'Complete the most famous 4-chord progression in music: Am (2) → F (5) → C (4) → G (3).',
    targetSequence: ['A_MIN', 'F_MAJ', 'C_MAJ', 'G_MAJ'],
    tip: 'Make a fist (0 fingers) anytime to palm-mute the ringing strings.'
  }
];

export const PRESET_SONGS = [
  {
    id: 'tum-hi-ho',
    title: 'Tum Hi Ho (Acoustic Progression)',
    artist: 'Arijit Singh Style',
    rawLyrics: `[Am] Hum tere bin ab [F] reh nahi sakte
[G] Tere bina kya [Em] wajood mera
[Am] Tujhse juda gar [F] ho jaayenge
[G] Toh khud se hi ho [Em] jaayenge judaa`
  },
  {
    id: 'perfect',
    title: 'Perfect (Acoustic Ballad)',
    artist: 'Ed Sheeran Style',
    rawLyrics: `[G] I found a love for [Em] me
[C] Darling just dive right [G] in
[G] Follow my lead [Em] well I found a girl
[C] Beautiful and [G] sweet`
  },
  {
    id: 'heavens-door',
    title: "Knockin' on Heaven's Door",
    artist: 'Classic Rock',
    rawLyrics: `[G] Mama take this badge [C] off of me
[G] I can't use it [Am] anymore
[G] It's getting dark too [C] dark to see
[G] Feels like I'm knockin' on [Am] heaven's door`
  }
];

const SHORT_TO_KEY = {
  C: 'C_MAJ',
  CMAJ: 'C_MAJ',
  G: 'G_MAJ',
  GMAJ: 'G_MAJ',
  AM: 'A_MIN',
  AMIN: 'A_MIN',
  EM: 'E_MIN',
  EMIN: 'E_MIN',
  F: 'F_MAJ',
  FMAJ: 'F_MAJ',
  MUTE: 'MUTE'
};

// Parses lyrics containing bracketed chords like "[Am] Hum tere bin [F] reh nahi sakte"
export function parseSongLyrics(rawText) {
  const lines = rawText
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);

  return lines.map((line, lineIdx) => {
    const regex = /\[([A-Za-z]+)\]/g;
    const steps = [];
    let match;
    while ((match = regex.exec(line)) !== null) {
      const code = match[1].toUpperCase();
      const chordKey = SHORT_TO_KEY[code] || 'C_MAJ';
      steps.push({ chordKey, label: match[1] });
    }
    if (steps.length === 0) {
      steps.push({ chordKey: 'C_MAJ', label: 'C' });
    }
    return {
      id: lineIdx,
      displayLine: line,
      steps
    };
  });
}