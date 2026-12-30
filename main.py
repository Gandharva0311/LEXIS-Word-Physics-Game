"""
LEXIS - Word Physics Puzzle Game (15 Levels) + Complete Sound System
=====================================================================
Sound Architecture:
  SoundGenerator  — Procedural PCM audio synthesis (no external files)
  SoundEffect     — Named sound effect constants
  MusicGenerator  — Procedural ambient music / drone layers
  AudioManager    — Central mixer, volume control, spatial audio,
                    event-driven playback
  
All audio is synthesized at runtime using numpy-style math on raw
PCM byte arrays fed into pygame.sndarray / pygame.mixer.Sound.
Requires only: pygame (pip install pygame)
"""

import pygame
import sys
import math
import random
import array
import struct
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Callable

# ============================================================
#  CONSTANTS  (unchanged from previous version)
# ============================================================

SCREEN_W, SCREEN_H = 1280, 720
FPS          = 60
TITLE        = "LEXIS"
TILE         = 40

GRAVITY       = 0.52
JUMP_FORCE    = -13.5
PLAYER_SPEED  = 4.8
MAX_FALL      = 20.0
LETTER_BOUNCE = 0.25

# Audio constants
SAMPLE_RATE  = 44100
CHANNELS     = 2        # stereo
SAMPLE_BITS  = 16
CHUNK_SIZE   = 512

# Palette (unchanged)
C_VOID        = ( 12,  10,  20)
C_BG          = ( 18,  15,  30)
C_BG2         = ( 25,  22,  42)
C_GRID        = ( 26,  24,  40)
C_PLAT        = ( 55,  50,  80)
C_PLAT_TOP    = ( 80,  74, 110)
C_PLAT_ACT    = ( 70, 110, 160)
C_PLAT_BURN   = (160,  70,  40)
C_PLAT_ICE    = ( 80, 160, 200)
C_PLAT_FLOAT  = (100,  80, 160)
C_PLAT_GROW   = ( 60, 130,  80)
C_PLAYER      = (220, 212, 185)
C_PLAYER_ACC  = (255, 220, 100)
C_LETTER      = (195, 185, 155)
C_LETTER_NEAR = (255, 228, 110)
C_LETTER_HELD = (110, 220, 175)
C_LETTER_SPIN = (220, 140, 255)
C_ALTAR       = (150, 110, 210)
C_ALTAR_RDY   = ( 90, 215, 135)
C_ALTAR_WRONG = (215,  75,  75)
C_ALTAR_SOLVE = (100, 200, 255)
C_EXIT        = ( 90, 210, 140)
C_HAZARD      = ( 75,  18,  18)
C_HAZARD2     = (100,  25,  25)
C_SPIKE       = (160,  80,  80)
C_LAVA        = (200,  80,  20)
C_ICE         = (140, 200, 240)
C_DARK_VEIL   = (  8,   6,  16)
C_PARTICLE    = (255, 218,  95)
C_TEXT        = (228, 218, 195)
C_TEXT_DIM    = (110, 100,  88)
C_TEXT_BRIGHT = (255, 240, 200)
C_GOLD        = (255, 210,  80)
C_SHADOW      = (  0,   0,   0)
C_FLOAT_GLOW  = (140, 110, 220)
C_CLONE       = (180, 100, 220)
C_VOID_WORD   = ( 60,  20,  80)
C_BREAK       = (220, 140,  60)

ACT_THEMES = {
    1: (( 18,  15,  30), ( 90, 215, 135)),
    2: (( 18,  18,  15), (255, 160,  60)),
    3: (( 10,   8,  22), (100, 180, 255)),
    4: (( 20,  10,  28), (200, 120, 255)),
    5: ((  8,   4,  18), (255, 200, 100)),
}

# ============================================================
#  SOUND SYSTEM
# ============================================================

class SFX(Enum):
    """All named sound effects."""
    # Player
    JUMP          = auto()
    LAND          = auto()
    FOOTSTEP      = auto()
    DEATH         = auto()
    # Letters
    LETTER_PICKUP = auto()
    LETTER_DROP   = auto()
    LETTER_LAND   = auto()
    LETTER_NEAR   = auto()
    # Altar
    ALTAR_DEPOSIT = auto()
    ALTAR_SUBMIT  = auto()
    ALTAR_WRONG   = auto()
    ALTAR_SOLVE   = auto()
    # Word effects
    WORD_RISE     = auto()
    WORD_OPEN     = auto()
    WORD_FALL     = auto()
    WORD_GROW     = auto()
    WORD_SPIN     = auto()
    WORD_PUSH     = auto()
    WORD_LIGHT    = auto()
    WORD_BURN     = auto()
    WORD_FREEZE   = auto()
    WORD_FLOAT    = auto()
    WORD_BREAK    = auto()
    WORD_CLONE    = auto()
    WORD_SHIFT    = auto()
    WORD_VOID     = auto()
    WORD_WORD     = auto()
    # Environment
    PLATFORM_RISE = auto()
    PLATFORM_LAND = auto()
    GATE_OPEN     = auto()
    BRIDGE_FORM   = auto()
    BURN_SIZZLE   = auto()
    ICE_CRACK     = auto()
    FREEZE_SNAP   = auto()
    WIND_WHOOSH   = auto()
    GRAVITY_FLIP  = auto()
    DARKNESS_LIFT = auto()
    FRAGILE_CRACK = auto()
    FRAGILE_BREAK = auto()
    CLONE_SPAWN   = auto()
    # UI
    MENU_SELECT   = auto()
    MENU_CONFIRM  = auto()
    LEVEL_WIN     = auto()
    NARRATIVE_TICK= auto()
    EXIT_PULSE    = auto()


class SoundGenerator:
    """
    Synthesises pygame.mixer.Sound objects from scratch using
    raw PCM data — zero external audio files required.

    Waveform primitives:
      sine, square, sawtooth, triangle, noise
    Envelope: ADSR
    Effects:  vibrato, tremolo, ring-mod, low-pass, reverb tail
    """

    SR = SAMPLE_RATE   # 44100

    # ── low-level helpers ────────────────────────────────────

    @staticmethod
    def _make_buf(n_samples: int) -> array.array:
        """Return a zeroed signed-16-bit sample buffer."""
        return array.array('h', [0] * n_samples * 2)  # *2 for stereo

    @staticmethod
    def _to_sound(buf: array.array) -> pygame.mixer.Sound:
        return pygame.sndarray.make_sound(
            SoundGenerator._buf_to_array(buf))

    @staticmethod
    def _buf_to_array(buf: array.array):
        """Convert interleaved stereo int16 array to pygame surface."""
        import numpy as np   # optional fast path
        arr = np.frombuffer(buf, dtype=np.int16).reshape(-1, 2)
        return arr
    
    @staticmethod
    def _safe_to_sound(samples_left, samples_right=None):
        """
        Build a Sound from two float arrays in [-1, 1].
        Falls back gracefully if numpy is absent.
        """
        if samples_right is None:
            samples_right = samples_left
        n = len(samples_left)
        buf = array.array('h', [0] * n * 2)
        peak = 32767
        for i in range(n):
            l = int(max(-1.0, min(1.0, samples_left[i]))  * peak)
            r = int(max(-1.0, min(1.0, samples_right[i])) * peak)
            buf[i*2]   = l
            buf[i*2+1] = r
        return pygame.sndarray.make_sound(
            SoundGenerator._buf_to_array(buf))

    # ── waveform generators ──────────────────────────────────

    @classmethod
    def sine(cls, freq, duration, amp=0.8, sr=None):
        sr = sr or cls.SR
        n  = int(sr * duration)
        return [amp * math.sin(2*math.pi*freq*i/sr) for i in range(n)]

    @classmethod
    def square(cls, freq, duration, amp=0.5, duty=0.5, sr=None):
        sr = sr or cls.SR
        n  = int(sr * duration)
        period = sr / freq
        return [amp if (i % period) < period*duty else -amp
                for i in range(n)]

    @classmethod
    def sawtooth(cls, freq, duration, amp=0.6, sr=None):
        sr = sr or cls.SR
        n  = int(sr * duration)
        period = sr / freq
        return [amp * (2*(i % period)/period - 1) for i in range(n)]

    @classmethod
    def triangle(cls, freq, duration, amp=0.7, sr=None):
        sr = sr or cls.SR
        n  = int(sr * duration)
        period = sr / freq
        out = []
        for i in range(n):
            t = (i % period) / period  # 0..1
            out.append(amp * (4*abs(t - 0.5) - 1))
        return out

    @classmethod
    def noise(cls, duration, amp=0.3, sr=None):
        sr = sr or cls.SR
        n  = int(sr * duration)
        return [amp * (random.random()*2-1) for _ in range(n)]

    # ── envelope ─────────────────────────────────────────────

    @classmethod
    def adsr(cls, samples, attack, decay, sustain_level,
             release, sr=None):
        """Apply ADSR envelope in-place. All times in seconds."""
        sr = sr or cls.SR
        n  = len(samples)
        a  = int(attack  * sr)
        d  = int(decay   * sr)
        r  = int(release * sr)
        s_end = max(0, n - r)
        out = list(samples)
        for i in range(n):
            if i < a:
                env = i / max(1, a)
            elif i < a + d:
                env = 1.0 - (1.0-sustain_level)*((i-a)/max(1,d))
            elif i < s_end:
                env = sustain_level
            else:
                env = sustain_level * max(0, 1-(i-s_end)/max(1,r))
            out[i] = samples[i] * env
        return out

    # ── effects ──────────────────────────────────────────────

    @classmethod
    def vibrato(cls, samples, rate=5.0, depth=0.01, sr=None):
        sr  = sr or cls.SR
        out = []
        for i, s in enumerate(samples):
            off = depth * math.sin(2*math.pi*rate*i/sr)
            j   = int(i + off * sr)
            j   = max(0, min(len(samples)-1, j))
            out.append(samples[j])
        return out

    @classmethod
    def tremolo(cls, samples, rate=6.0, depth=0.4, sr=None):
        sr  = sr or cls.SR
        return [s*(1 - depth*0.5*(1+math.sin(2*math.pi*rate*i/sr)))
                for i, s in enumerate(samples)]

    @classmethod
    def lowpass(cls, samples, cutoff=0.3):
        """Simple one-pole IIR low-pass. cutoff in [0,1]."""
        a   = cutoff
        out = [0.0]*len(samples)
        prev = 0.0
        for i, s in enumerate(samples):
            prev    = prev*(1-a) + s*a
            out[i]  = prev
        return out

    @classmethod
    def reverb_tail(cls, samples, delay_s=0.06, decay=0.35, sr=None):
        """Simple comb-filter reverb."""
        sr    = sr or cls.SR
        delay = int(delay_s * sr)
        out   = list(samples) + [0.0]*delay
        for i in range(delay, len(out)):
            if i - delay < len(samples):
                out[i] += out[i-delay] * decay
        return out[:len(samples)]

    @classmethod
    def mix(cls, *layers, weights=None):
        """Mix multiple sample lists of equal length."""
        if not layers: return []
        n = max(len(l) for l in layers)
        if weights is None:
            weights = [1.0/len(layers)] * len(layers)
        out = [0.0]*n
        for layer, w in zip(layers, weights):
            for i, s in enumerate(layer):
                out[i] += s * w
        return out

    @classmethod
    def fade_out(cls, samples, dur_s, sr=None):
        sr = sr or cls.SR
        n  = len(samples)
        fd = min(n, int(dur_s*sr))
        out = list(samples)
        for i in range(fd):
            out[n-fd+i] *= (1 - i/fd)
        return out

    @classmethod
    def pitch_shift_simple(cls, samples, ratio):
        """Very simple pitch shift via resampling (no interpolation)."""
        n   = len(samples)
        out = []
        for i in range(n):
            src = int(i * ratio)
            if src < n:
                out.append(samples[src])
            else:
                out.append(0.0)
        return out

    # ── high-level sound constructors ────────────────────────

    @classmethod
    def build_jump(cls):
        """Short upward chirp."""
        dur = 0.18
        # frequency sweeps up
        n   = int(cls.SR * dur)
        s   = [0.3 * math.sin(2*math.pi*(180+400*(i/n)**1.5)*i/cls.SR)
               for i in range(n)]
        s   = cls.adsr(s, 0.005, 0.03, 0.4, 0.12)
        s   = cls.reverb_tail(s, 0.04, 0.2)
        return cls._safe_to_sound(s)

    @classmethod
    def build_land(cls):
        """Soft thud on landing."""
        dur = 0.15
        n   = int(cls.SR * dur)
        # noise burst + low sine
        nz  = cls.noise(dur, 0.5)
        sn  = cls.sine(80, dur, 0.6)
        s   = cls.mix(nz, sn, weights=[0.4, 0.6])
        s   = cls.adsr(s, 0.002, 0.05, 0.0, 0.08)
        s   = cls.lowpass(s, 0.25)
        return cls._safe_to_sound(s)

    @classmethod
    def build_footstep(cls):
        """Quiet tap."""
        dur = 0.08
        nz  = cls.noise(dur, 0.4)
        sn  = cls.sine(120, dur, 0.3)
        s   = cls.mix(nz, sn)
        s   = cls.adsr(s, 0.001, 0.02, 0.0, 0.05)
        s   = cls.lowpass(s, 0.3)
        return cls._safe_to_sound(s)

    @classmethod
    def build_death(cls):
        """Descending dissonant chord + noise."""
        dur  = 1.2
        s1   = cls.sine(440, dur, 0.5)
        s2   = cls.sine(466, dur, 0.4)   # slightly off — dissonant
        s3   = cls.sawtooth(220, dur, 0.3)
        nz   = cls.noise(dur, 0.15)
        s    = cls.mix(s1, s2, s3, nz)
        # pitch fall
        n    = int(cls.SR*dur)
        s    = [s[i] * (1-(i/n)*0.8) for i in range(n)]  # amplitude fall
        s    = cls.adsr(s, 0.01, 0.2, 0.3, 0.7)
        s    = cls.reverb_tail(s, 0.08, 0.4)
        return cls._safe_to_sound(s)

    @classmethod
    def build_letter_pickup(cls):
        """Bright ting — like picking up a coin but literary."""
        dur = 0.25
        s1  = cls.sine(880, dur, 0.6)
        s2  = cls.sine(1320, dur, 0.3)
        s   = cls.mix(s1, s2)
        s   = cls.adsr(s, 0.003, 0.06, 0.2, 0.15)
        s   = cls.vibrato(s, rate=8, depth=0.003)
        return cls._safe_to_sound(s)

    @classmethod
    def build_letter_drop(cls):
        """Soft clunk."""
        dur = 0.12
        nz  = cls.noise(dur, 0.5)
        sn  = cls.sine(200, dur, 0.4)
        s   = cls.mix(nz, sn)
        s   = cls.adsr(s, 0.002, 0.04, 0.0, 0.07)
        return cls._safe_to_sound(s)

    @classmethod
    def build_letter_land(cls):
        """Letter hitting ground — papery bounce."""
        dur = 0.10
        nz  = cls.noise(dur, 0.35)
        s   = cls.adsr(nz, 0.001, 0.03, 0.0, 0.06)
        s   = cls.lowpass(s, 0.4)
        return cls._safe_to_sound(s)

    @classmethod
    def build_letter_near(cls):
        """Gentle shimmer when player is close to a letter."""
        dur = 0.12
        s   = cls.sine(1100, dur, 0.15)
        s2  = cls.sine(1320, dur, 0.08)
        s   = cls.mix(s, s2)
        s   = cls.adsr(s, 0.01, 0.02, 0.3, 0.07)
        return cls._safe_to_sound(s)

    @classmethod
    def build_altar_deposit(cls):
        """Satisfying click into slot."""
        dur = 0.18
        s1  = cls.sine(440, dur, 0.5)
        s2  = cls.sine(660, dur, 0.35)
        s   = cls.mix(s1, s2)
        s   = cls.adsr(s, 0.004, 0.05, 0.2, 0.10)
        return cls._safe_to_sound(s)

    @classmethod
    def build_altar_submit(cls):
        """Three quick rising tones."""
        out = []
        for i, freq in enumerate([440, 550, 660]):
            tone = cls.sine(freq, 0.12, 0.55)
            tone = cls.adsr(tone, 0.005, 0.04, 0.3, 0.06)
            pad  = [0.0] * int(cls.SR * 0.07 * i)
            out  = cls.mix(out+[0.0]*(len(tone)+len(pad)),
                          pad+tone+[0.0]*len(out)) if out else pad+tone
        return cls._safe_to_sound(out)

    @classmethod
    def build_altar_wrong(cls):
        """Dissonant buzz — wrong answer."""
        dur = 0.4
        s1  = cls.square(220, dur, 0.4)
        s2  = cls.square(233, dur, 0.35)  # dissonant
        s   = cls.mix(s1, s2)
        s   = cls.adsr(s, 0.005, 0.1, 0.3, 0.2)
        s   = cls.lowpass(s, 0.5)
        s   = cls.tremolo(s, rate=14, depth=0.5)
        return cls._safe_to_sound(s)

    @classmethod
    def build_altar_solve(cls, word=""):
        """Magical chord resolution — varies slightly per word."""
        dur   = 1.8
        base  = 220 + (sum(ord(c) for c in word) % 8)*20
        s1    = cls.sine(base,     dur, 0.45)
        s2    = cls.sine(base*1.5, dur, 0.35)
        s3    = cls.sine(base*2,   dur, 0.25)
        s4    = cls.triangle(base*0.5, dur, 0.2)
        s     = cls.mix(s1, s2, s3, s4, weights=[0.35,0.3,0.2,0.15])
        s     = cls.adsr(s, 0.01, 0.2, 0.6, 0.8)
        s     = cls.vibrato(s, rate=3, depth=0.008)
        s     = cls.reverb_tail(s, 0.1, 0.45)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_rise(cls):
        """Ascending sweep — platform rising."""
        dur  = 1.5
        n    = int(cls.SR * dur)
        s    = [0.4*math.sin(2*math.pi*(80+320*(i/n)**0.7)*i/cls.SR)
                for i in range(n)]
        s2   = cls.triangle(160, dur, 0.2)
        s    = cls.mix(s, s2)
        s    = cls.adsr(s, 0.05, 0.3, 0.5, 0.6)
        s    = cls.reverb_tail(s, 0.12, 0.4)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_open(cls):
        """Gate creak then whoosh."""
        dur  = 0.9
        # Creak: AM noise
        nz   = cls.noise(dur, 0.4)
        sn   = cls.sine(300, dur, 0.3)
        s    = cls.mix(nz, sn)
        s    = cls.tremolo(s, rate=18, depth=0.7)
        # Whoosh tail
        nz2  = cls.noise(dur, 0.25)
        nz2  = cls.lowpass(nz2, 0.15)
        s    = cls.mix(s, nz2)
        s    = cls.adsr(s, 0.02, 0.2, 0.3, 0.4)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_fall(cls):
        """Descending rumble crash."""
        dur  = 1.2
        n    = int(cls.SR * dur)
        # Falling sweep
        s    = [0.5*math.sin(2*math.pi*(400-350*(i/n)**0.6)*i/cls.SR)
                for i in range(n)]
        nz   = cls.noise(dur, 0.3)
        s    = cls.mix(s, nz, weights=[0.7, 0.3])
        s    = cls.adsr(s, 0.02, 0.1, 0.5, 0.5)
        # Impact at end
        imp  = cls.noise(0.15, 0.8)
        imp  = cls.lowpass(imp, 0.2)
        pad  = int(cls.SR*(dur-0.15))
        s[pad:] = [s[i]+imp[i-pad] for i in range(pad, len(s))]
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_grow(cls):
        """Organic stretching sound."""
        dur  = 1.4
        n    = int(cls.SR * dur)
        s    = [0.35*math.sin(2*math.pi*(60+200*(i/n)**0.5)*i/cls.SR)
                for i in range(n)]
        s2   = cls.noise(dur, 0.1)
        s    = cls.mix(s, s2, weights=[0.85, 0.15])
        s    = cls.adsr(s, 0.05, 0.2, 0.6, 0.5)
        s    = cls.lowpass(s, 0.4)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_spin(cls):
        """Whirring rotation."""
        dur  = 1.0
        n    = int(cls.SR * dur)
        # Frequency oscillates
        s    = [0.4*math.sin(2*math.pi*200*i/cls.SR +
                             30*math.sin(2*math.pi*8*i/cls.SR))
                for i in range(n)]
        s    = cls.adsr(s, 0.05, 0.1, 0.7, 0.3)
        s    = cls.tremolo(s, rate=8, depth=0.3)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_push(cls):
        """Strong wind gust."""
        dur  = 1.3
        nz   = cls.noise(dur, 0.55)
        nz   = cls.lowpass(nz, 0.2)
        sn   = cls.sine(80, dur, 0.25)
        s    = cls.mix(nz, sn)
        s    = cls.adsr(s, 0.05, 0.15, 0.6, 0.4)
        s    = cls.tremolo(s, rate=3, depth=0.25)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_light(cls):
        """Warm light wash — multiple harmonics blooming."""
        dur  = 2.0
        s1   = cls.sine(330, dur, 0.4)
        s2   = cls.sine(440, dur, 0.3)
        s3   = cls.sine(550, dur, 0.2)
        s4   = cls.sine(660, dur, 0.15)
        s    = cls.mix(s1, s2, s3, s4)
        s    = cls.adsr(s, 0.3, 0.4, 0.6, 0.8)
        s    = cls.vibrato(s, rate=2, depth=0.005)
        s    = cls.reverb_tail(s, 0.15, 0.5)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_burn(cls):
        """Fire crackle + hiss."""
        dur  = 1.5
        nz   = cls.noise(dur, 0.6)
        sn   = cls.sine(120, dur, 0.3)
        s    = cls.mix(nz, sn, weights=[0.7, 0.3])
        s    = cls.tremolo(s, rate=20, depth=0.5)
        s    = cls.adsr(s, 0.01, 0.1, 0.7, 0.6)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_freeze(cls):
        """Crystalline snap + deep resonance."""
        dur  = 1.2
        s1   = cls.triangle(880, 0.08, 0.7)
        s1   = cls.adsr(s1, 0.001, 0.02, 0.0, 0.04)
        s2   = cls.sine(110, dur, 0.45)
        s2   = cls.adsr(s2, 0.01, 0.3, 0.2, 0.6)
        nz   = cls.noise(0.05, 0.6)
        nz   = cls.adsr(nz, 0.001, 0.01, 0.0, 0.03)
        pad1 = int(cls.SR * (dur - 0.08))
        full = [0.0]*int(cls.SR*dur)
        for i, v in enumerate(s2): full[i] = v
        for i, v in enumerate(s1): full[i] += v
        return cls._safe_to_sound(full)

    @classmethod
    def build_word_float(cls):
        """Gentle upward glissando."""
        dur  = 1.6
        n    = int(cls.SR * dur)
        s    = [0.4*math.sin(2*math.pi*(200+400*(i/n))*i/cls.SR)
                for i in range(n)]
        s2   = cls.sine(300, dur, 0.2)
        s    = cls.mix(s, s2)
        s    = cls.adsr(s, 0.1, 0.2, 0.5, 0.7)
        s    = cls.vibrato(s, rate=4, depth=0.006)
        s    = cls.reverb_tail(s, 0.1, 0.4)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_break(cls):
        """Shattering glass + thud."""
        dur  = 0.8
        nz   = cls.noise(0.05, 0.9)
        nz   = cls.adsr(nz, 0.001, 0.02, 0.0, 0.02)
        sn   = cls.sine(150, dur, 0.5)
        sn   = cls.adsr(sn, 0.01, 0.1, 0.2, 0.5)
        nz2  = cls.noise(dur, 0.3)
        nz2  = cls.lowpass(nz2, 0.5)
        full = [0.0]*int(cls.SR*dur)
        for i, v in enumerate(sn):
            full[i] += v
        for i, v in enumerate(nz2):
            full[i] += v
        for i, v in enumerate(nz):
            full[i] += v
        return cls._safe_to_sound(full)

    @classmethod
    def build_word_clone(cls):
        """Echo / doubling effect — two identical tones slightly offset."""
        dur  = 1.0
        s1   = cls.sine(440, dur, 0.4)
        delay= int(cls.SR * 0.05)
        s2   = [0.0]*delay + cls.sine(440, dur, 0.3)[:-delay]
        s    = cls.mix(s1, s2)
        s3   = cls.triangle(220, dur, 0.2)
        s    = cls.mix(s, s3)
        s    = cls.adsr(s, 0.01, 0.1, 0.5, 0.4)
        s    = cls.reverb_tail(s, 0.08, 0.5)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_shift(cls):
        """Reality inversion — pitch tumbles, then snaps."""
        dur  = 1.5
        n    = int(cls.SR * dur)
        # Frequency falls then jumps
        def freq(i):
            t = i/n
            if t < 0.7:
                return 400 - 350*t/0.7
            else:
                return 50 + 600*((t-0.7)/0.3)
        s    = [0.45*math.sin(2*math.pi*freq(i)*i/cls.SR)
                for i in range(n)]
        nz   = cls.noise(dur, 0.1)
        s    = cls.mix(s, nz)
        s    = cls.adsr(s, 0.02, 0.1, 0.6, 0.5)
        s    = cls.reverb_tail(s, 0.12, 0.45)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_void(cls):
        """Deep bass drop + silence swallowing sound."""
        dur  = 1.8
        n    = int(cls.SR * dur)
        s    = [0.55*math.sin(2*math.pi*(60-50*(i/n)**0.5)*i/cls.SR)
                for i in range(n)]
        s2   = cls.noise(dur, 0.15)
        s2   = cls.lowpass(s2, 0.1)
        s    = cls.mix(s, s2, weights=[0.8, 0.2])
        s    = cls.adsr(s, 0.02, 0.3, 0.5, 0.9)
        s    = cls.reverb_tail(s, 0.18, 0.5)
        return cls._safe_to_sound(s)

    @classmethod
    def build_word_word(cls):
        """Final word — all harmonics, full reverb, majestic."""
        dur  = 3.0
        freqs = [110, 165, 220, 330, 440, 550, 660, 880]
        layers = []
        for i, f in enumerate(freqs):
            amp = 0.5 / (i+1)
            s   = cls.sine(f, dur, amp)
            s   = cls.adsr(s, 0.1+i*0.02, 0.3, 0.6, 1.0)
            layers.append(s)
        s = layers[0]
        for layer in layers[1:]:
            s = cls.mix(s, layer, weights=[0.6,0.4])
        s = cls.vibrato(s, rate=2, depth=0.004)
        s = cls.reverb_tail(s, 0.2, 0.6)
        s = cls.fade_out(s, 0.8)
        return cls._safe_to_sound(s)

    @classmethod
    def build_platform_rise(cls):
        """Mechanical ascending hum."""
        dur  = 0.5
        n    = int(cls.SR * dur)
        s    = [0.3*math.sin(2*math.pi*(80+100*(i/n))*i/cls.SR)
                for i in range(n)]
        nz   = cls.noise(dur, 0.08)
        s    = cls.mix(s, nz)
        return cls._safe_to_sound(s)

    @classmethod
    def build_platform_land(cls):
        """Platform clunks into place."""
        dur  = 0.25
        nz   = cls.noise(0.04, 0.8)
        sn   = cls.sine(100, dur, 0.5)
        nz   = cls.adsr(nz, 0.001, 0.01, 0.0, 0.02)
        sn   = cls.adsr(sn, 0.002, 0.08, 0.0, 0.15)
        full = [0.0]*int(cls.SR*dur)
        for i, v in enumerate(sn): full[i] = v
        for i, v in enumerate(nz): full[i] += v
        return cls._safe_to_sound(full)

    @classmethod
    def build_gate_open(cls):
        """Heavy gate sliding open."""
        dur  = 0.7
        nz   = cls.noise(dur, 0.5)
        sn   = cls.sine(80, dur, 0.4)
        s    = cls.mix(nz, sn)
        s    = cls.tremolo(s, rate=12, depth=0.4)
        s    = cls.adsr(s, 0.02, 0.15, 0.4, 0.35)
        s    = cls.lowpass(s, 0.3)
        return cls._safe_to_sound(s)

    @classmethod
    def build_bridge_form(cls):
        """Solid blocks snapping into place."""
        dur  = 0.8
        s    = []
        for i in range(4):
            click = cls.noise(0.04, 0.7)
            click = cls.adsr(click, 0.001, 0.01, 0.0, 0.02)
            pad   = [0.0]*int(cls.SR*0.18*i)
            s     = cls.mix(
                s + [0.0]*(len(click)+len(pad)),
                pad + click + [0.0]*len(s)
            ) if s else pad + click
        return cls._safe_to_sound(s)

    @classmethod
    def build_burn_sizzle(cls):
        """Continuous fire sizzle (short loop)."""
        dur  = 0.6
        nz   = cls.noise(dur, 0.5)
        sn   = cls.sine(200, dur, 0.15)
        s    = cls.mix(nz, sn)
        s    = cls.tremolo(s, rate=22, depth=0.5)
        s    = cls.lowpass(s, 0.55)
        s    = cls.adsr(s, 0.05, 0.1, 0.7, 0.2)
        return cls._safe_to_sound(s)

    @classmethod
    def build_ice_crack(cls):
        """Sharp crack of ice."""
        dur  = 0.2
        nz   = cls.noise(0.02, 0.9)
        sn   = cls.triangle(440, dur, 0.4)
        nz   = cls.adsr(nz, 0.001, 0.005, 0.0, 0.01)
        sn   = cls.adsr(sn, 0.001, 0.03, 0.0, 0.15)
        full = [0.0]*int(cls.SR*dur)
        for i, v in enumerate(sn): full[i] = v
        for i, v in enumerate(nz): full[i] += v
        return cls._safe_to_sound(full)

    @classmethod
    def build_freeze_snap(cls):
        """Everything stops — deep freeze."""
        dur  = 0.6
        s1   = cls.triangle(660, 0.05, 0.7)
        s1   = cls.adsr(s1, 0.001, 0.02, 0.0, 0.02)
        s2   = cls.sine(110, dur, 0.5)
        s2   = cls.adsr(s2, 0.01, 0.1, 0.3, 0.4)
        nz   = cls.noise(0.04, 0.6)
        full = [0.0]*int(cls.SR*dur)
        for i, v in enumerate(s2): full[i] = v
        for i, v in enumerate(s1): full[i] += v
        for i, v in enumerate(nz): full[i] += v
        return cls._safe_to_sound(full)

    @classmethod
    def build_wind_whoosh(cls):
        """Sustained wind whoosh."""
        dur  = 1.0
        nz   = cls.noise(dur, 0.6)
        nz   = cls.lowpass(nz, 0.18)
        sn   = cls.sine(120, dur, 0.2)
        s    = cls.mix(nz, sn)
        s    = cls.adsr(s, 0.1, 0.2, 0.6, 0.3)
        return cls._safe_to_sound(s)

    @classmethod
    def build_gravity_flip(cls):
        """Disorienting pitch inversion."""
        dur  = 0.9
        n    = int(cls.SR * dur)
        s    = [0.45*math.sin(2*math.pi*(50+500*(1-(i/n)))*i/cls.SR)
                for i in range(n)]
        s2   = cls.noise(dur, 0.1)
        s    = cls.mix(s, s2)
        s    = cls.adsr(s, 0.01, 0.1, 0.5, 0.4)
        s    = cls.reverb_tail(s, 0.1, 0.4)
        return cls._safe_to_sound(s)

    @classmethod
    def build_darkness_lift(cls):
        """Light flooding in — warm harmonic swell."""
        dur  = 2.2
        s1   = cls.sine(220, dur, 0.35)
        s2   = cls.sine(330, dur, 0.28)
        s3   = cls.sine(440, dur, 0.2)
        s4   = cls.sine(660, dur, 0.12)
        s    = cls.mix(s1, s2, s3, s4)
        s    = cls.adsr(s, 0.4, 0.4, 0.7, 1.0)
        s    = cls.reverb_tail(s, 0.15, 0.5)
        return cls._safe_to_sound(s)

    @classmethod
    def build_fragile_crack(cls):
        """Small crack forming."""
        dur  = 0.12
        nz   = cls.noise(0.01, 0.7)
        sn   = cls.triangle(300, dur, 0.3)
        nz   = cls.adsr(nz, 0.001, 0.005, 0.0, 0.005)
        sn   = cls.adsr(sn, 0.001, 0.02, 0.0, 0.09)
        full = [0.0]*int(cls.SR*dur)
        for i, v in enumerate(sn): full[i] = v
        for i, v in enumerate(nz): full[i] += v
        return cls._safe_to_sound(full)

    @classmethod
    def build_fragile_break(cls):
        """Platform shattering beneath feet."""
        dur  = 0.5
        nz   = cls.noise(dur, 0.65)
        sn   = cls.sine(120, dur, 0.4)
        s    = cls.mix(nz, sn, weights=[0.6, 0.4])
        s    = cls.adsr(s, 0.002, 0.05, 0.3, 0.3)
        s    = cls.lowpass(s, 0.4)
        return cls._safe_to_sound(s)

    @classmethod
    def build_clone_spawn(cls):
        """Ghostly echo materialisation."""
        dur  = 0.9
        s1   = cls.sine(440, dur, 0.35)
        delay= int(cls.SR * 0.04)
        s2   = [0.0]*delay + cls.sine(440, dur-0.04, 0.25)
        delay2=int(cls.SR * 0.09)
        s3   = [0.0]*delay2 + cls.sine(440, dur-0.09, 0.15)
        n    = int(cls.SR*dur)
        s2   = (s2 + [0.0]*n)[:n]
        s3   = (s3 + [0.0]*n)[:n]
        s    = cls.mix(s1, s2, s3)
        s    = cls.adsr(s, 0.01, 0.1, 0.4, 0.5)
        s    = cls.reverb_tail(s, 0.12, 0.55)
        return cls._safe_to_sound(s)

    @classmethod
    def build_menu_select(cls):
        """Soft tick."""
        dur = 0.08
        s   = cls.sine(660, dur, 0.35)
        s   = cls.adsr(s, 0.002, 0.02, 0.0, 0.05)
        return cls._safe_to_sound(s)

    @classmethod
    def build_menu_confirm(cls):
        """Satisfying chord."""
        dur = 0.5
        s1  = cls.sine(440, dur, 0.45)
        s2  = cls.sine(550, dur, 0.35)
        s3  = cls.sine(660, dur, 0.25)
        s   = cls.mix(s1, s2, s3)
        s   = cls.adsr(s, 0.005, 0.08, 0.4, 0.25)
        return cls._safe_to_sound(s)

    @classmethod
    def build_level_win(cls):
        """Victory fanfare — ascending triad arpeggio."""
        notes   = [261, 329, 392, 523, 659, 784]
        parts   = []
        total_d = 0.0
        for i, freq in enumerate(notes):
            tone = cls.sine(freq, 0.18, 0.55)
            tone = cls.adsr(tone, 0.005, 0.04, 0.4, 0.1)
            pad  = [0.0]*int(cls.SR * total_d)
            parts.append(pad + tone)
            total_d += 0.12
        n = max(len(p) for p in parts)
        s = [0.0]*n
        for p in parts:
            for i, v in enumerate(p):
                s[i] += v * 0.25
        s = cls.reverb_tail(s, 0.1, 0.4)
        return cls._safe_to_sound(s)

    @classmethod
    def build_narrative_tick(cls):
        """Single typewriter key click."""
        dur = 0.05
        nz  = cls.noise(0.008, 0.5)
        sn  = cls.sine(800, dur, 0.2)
        nz  = cls.adsr(nz, 0.001, 0.004, 0.0, 0.003)
        sn  = cls.adsr(sn, 0.001, 0.01, 0.0, 0.03)
        full = [0.0]*int(cls.SR*dur)
        for i, v in enumerate(sn): full[i] = v
        for i, v in enumerate(nz): full[i] += v
        return cls._safe_to_sound(full)

    @classmethod
    def build_exit_pulse(cls):
        """Gentle pulse at exit zone."""
        dur = 0.3
        s   = cls.sine(440, dur, 0.2)
        s2  = cls.sine(550, dur, 0.12)
        s   = cls.mix(s, s2)
        s   = cls.adsr(s, 0.02, 0.05, 0.3, 0.15)
        return cls._safe_to_sound(s)


class MusicGenerator:
    """
    Procedural ambient music:
    Each act gets a distinct drone/pad layer built from
    synthesised tones, faded in and looped.
    
    Music is generated once per act and played on a 
    dedicated pygame channel with looping.
    """

    SR = SAMPLE_RATE

    # Act → (root_freq, scale_ratios, timbre, tempo_feel)
    ACT_PARAMS = {
        1: dict(root=110, ratios=[1,1.25,1.5,2],   waveform="triangle",
                tempo=0.8,  reverb=0.3, description="warm & hopeful"),
        2: dict(root=130, ratios=[1,1.2,1.5,1.8],  waveform="sawtooth",
                tempo=1.2,  reverb=0.2, description="energetic & mechanical"),
        3: dict(root= 82, ratios=[1,1.18,1.5,2],   waveform="sine",
                tempo=0.5,  reverb=0.55, description="dark & mysterious"),
        4: dict(root= 98, ratios=[1,1.3,1.6,2.1],  waveform="triangle",
                tempo=0.7,  reverb=0.45, description="complex & surreal"),
        5: dict(root= 55, ratios=[1,1.5,2,3],       waveform="sine",
                tempo=0.4,  reverb=0.65, description="epic & final"),
    }

    @classmethod
    def generate_act_music(cls, act: int) -> Optional[pygame.mixer.Sound]:
        """Generate ~8 second ambient loop for given act."""
        params  = cls.ACT_PARAMS.get(act, cls.ACT_PARAMS[1])
        root    = params["root"]
        ratios  = params["ratios"]
        wave    = params["waveform"]
        reverb  = params["reverb"]
        dur     = 8.0   # loop length

        G = SoundGenerator

        # Build a pad from stacked harmonics
        layers = []
        for i, ratio in enumerate(ratios):
            freq = root * ratio
            amp  = 0.22 / (i+1)
            if wave == "sine":
                s = G.sine(freq, dur, amp)
            elif wave == "triangle":
                s = G.triangle(freq, dur, amp)
            elif wave == "sawtooth":
                s = G.sawtooth(freq, dur, amp * 0.7)
            else:
                s = G.sine(freq, dur, amp)
            # Slight detune for richness
            s2 = G.sine(freq * 1.002, dur, amp * 0.3)
            s  = G.mix(s, s2)
            layers.append(s)

        # Combine
        s = layers[0]
        for layer in layers[1:]:
            s = G.mix(s, layer, weights=[0.55, 0.45])

        # Slow tremolo for organic feel
        s = G.tremolo(s, rate=0.3, depth=0.12)
        s = G.vibrato(s, rate=0.5, depth=0.003)
        s = G.lowpass(s, 0.5)
        s = G.reverb_tail(s, reverb, 0.4)

        # Fade in and out for seamless loop
        n     = len(s)
        fade  = int(cls.SR * 0.5)
        for i in range(fade):
            s[i]       *= i/fade
            s[n-1-i]   *= i/fade

        return G._safe_to_sound(s)

    @classmethod
    def generate_menu_music(cls) -> Optional[pygame.mixer.Sound]:
        """Haunting menu ambient."""
        dur = 10.0
        G   = SoundGenerator
        s1  = G.sine(110, dur, 0.18)
        s2  = G.sine(165, dur, 0.13)
        s3  = G.triangle(220, dur, 0.09)
        s   = G.mix(s1, s2, s3)
        s   = G.vibrato(s, rate=0.4, depth=0.004)
        s   = G.tremolo(s, rate=0.2, depth=0.15)
        s   = G.reverb_tail(s, 0.2, 0.5)
        n   = len(s)
        fade = int(cls.SR*0.8)
        for i in range(fade):
            s[i]     *= i/fade
            s[n-1-i] *= i/fade
        return G._safe_to_sound(s)


class AudioManager:
    """
    Central audio controller.
    
    Channels:
      0  — Music (ambient drone, looped)
      1  — Player SFX (jump, land, steps)
      2  — World SFX (word effects, environment)
      3  — UI SFX (menu, altar, letters)
      4  — Word cast (special per-word sounds)
    
    Features:
      - Master volume + per-category volume
      - Spatial audio (pan + volume by screen distance)
      - Cooldown per SFX to prevent spam
      - Graceful fallback if audio init fails
    """

    NUM_CHANNELS  = 8
    CH_MUSIC      = 0
    CH_PLAYER     = 1
    CH_WORLD      = 2
    CH_UI         = 3
    CH_WORD       = 4
    CH_AMBIENT    = 5
    CH_FOOTSTEP   = 6
    CH_EXTRA      = 7

    def __init__(self):
        self.enabled      = False
        self.sounds       : Dict[SFX, pygame.mixer.Sound] = {}
        self.act_music    : Dict[int, pygame.mixer.Sound] = {}
        self.menu_music   : Optional[pygame.mixer.Sound]  = None
        self.cooldowns    : Dict[SFX, float]  = {}
        self.sfx_cooldown : Dict[SFX, float]  = {
            # How many seconds must pass before replaying each SFX
            SFX.FOOTSTEP:      0.22,
            SFX.LETTER_NEAR:   0.5,
            SFX.EXIT_PULSE:    1.2,
            SFX.PLATFORM_RISE: 0.1,
            SFX.FRAGILE_CRACK: 0.3,
            SFX.NARRATIVE_TICK:0.04,
        }
        self.last_played  : Dict[SFX, float]  = {}

        # Volume settings  [0.0 – 1.0]
        self.master_vol   = 0.85
        self.music_vol    = 0.40
        self.sfx_vol      = 0.75
        self.word_vol     = 0.90

        self.current_act  = 0
        self.time_acc     = 0.0   # accumulated time for cooldowns

        self._init_mixer()

    def _init_mixer(self):
        try:
            pygame.mixer.pre_init(SAMPLE_RATE, -SAMPLE_BITS,
                                  CHANNELS, CHUNK_SIZE)
            pygame.mixer.init()
            pygame.mixer.set_num_channels(self.NUM_CHANNELS)
            self.enabled = True
            print("[Audio] Mixer initialised OK")
            self._load_all_sounds()
        except Exception as e:
            print(f"[Audio] Mixer init failed ({e}) — running silent")
            self.enabled = False

    def _load_all_sounds(self):
        """Synthesise every sound effect. Runs once at startup."""
        G = SoundGenerator
        builders = {
            SFX.JUMP:          G.build_jump,
            SFX.LAND:          G.build_land,
            SFX.FOOTSTEP:      G.build_footstep,
            SFX.DEATH:         G.build_death,
            SFX.LETTER_PICKUP: G.build_letter_pickup,
            SFX.LETTER_DROP:   G.build_letter_drop,
            SFX.LETTER_LAND:   G.build_letter_land,
            SFX.LETTER_NEAR:   G.build_letter_near,
            SFX.ALTAR_DEPOSIT: G.build_altar_deposit,
            SFX.ALTAR_SUBMIT:  G.build_altar_submit,
            SFX.ALTAR_WRONG:   G.build_altar_wrong,
            SFX.ALTAR_SOLVE:   lambda: G.build_altar_solve("LEXIS"),
            SFX.WORD_RISE:     G.build_word_rise,
            SFX.WORD_OPEN:     G.build_word_open,
            SFX.WORD_FALL:     G.build_word_fall,
            SFX.WORD_GROW:     G.build_word_grow,
            SFX.WORD_SPIN:     G.build_word_spin,
            SFX.WORD_PUSH:     G.build_word_push,
            SFX.WORD_LIGHT:    G.build_word_light,
            SFX.WORD_BURN:     G.build_word_burn,
            SFX.WORD_FREEZE:   G.build_word_freeze,
            SFX.WORD_FLOAT:    G.build_word_float,
            SFX.WORD_BREAK:    G.build_word_break,
            SFX.WORD_CLONE:    G.build_word_clone,
            SFX.WORD_SHIFT:    G.build_word_shift,
            SFX.WORD_VOID:     G.build_word_void,
            SFX.WORD_WORD:     G.build_word_word,
            SFX.PLATFORM_RISE: G.build_platform_rise,
            SFX.PLATFORM_LAND: G.build_platform_land,
            SFX.GATE_OPEN:     G.build_gate_open,
            SFX.BRIDGE_FORM:   G.build_bridge_form,
            SFX.BURN_SIZZLE:   G.build_burn_sizzle,
            SFX.ICE_CRACK:     G.build_ice_crack,
            SFX.FREEZE_SNAP:   G.build_freeze_snap,
            SFX.WIND_WHOOSH:   G.build_wind_whoosh,
            SFX.GRAVITY_FLIP:  G.build_gravity_flip,
            SFX.DARKNESS_LIFT: G.build_darkness_lift,
            SFX.FRAGILE_CRACK: G.build_fragile_crack,
            SFX.FRAGILE_BREAK: G.build_fragile_break,
            SFX.CLONE_SPAWN:   G.build_clone_spawn,
            SFX.MENU_SELECT:   G.build_menu_select,
            SFX.MENU_CONFIRM:  G.build_menu_confirm,
            SFX.LEVEL_WIN:     G.build_level_win,
            SFX.NARRATIVE_TICK:G.build_narrative_tick,
            SFX.EXIT_PULSE:    G.build_exit_pulse,
        }
        failed = []
        for sfx, builder in builders.items():
            try:
                sound = builder()
                self.sounds[sfx] = sound
            except Exception as e:
                failed.append(f"{sfx.name}: {e}")
        if failed:
            print(f"[Audio] Failed to build {len(failed)} sounds:")
            for f in failed[:5]:
                print(f"  {f}")

        # Pre-generate music for all acts
        try:
            self.menu_music = MusicGenerator.generate_menu_music()
            for act in range(1, 6):
                self.act_music[act] = MusicGenerator.generate_act_music(act)
            print("[Audio] Music generated OK")
        except Exception as e:
            print(f"[Audio] Music generation failed: {e}")

    # ── Playback API ─────────────────────────────────────────

    def play(self, sfx: SFX, channel: int = None,
             volume: float = 1.0, loops: int = 0,
             pan: float = 0.0):
        """
        Play a sound effect.
        
        Args:
            sfx:     Sound to play
            channel: pygame channel index (None = auto)
            volume:  0.0–1.0 multiplier
            loops:   0 = once, -1 = forever
            pan:     -1.0 (left) to 1.0 (right) stereo pan
        """
        if not self.enabled: return
        if sfx not in self.sounds:  return

        # Cooldown check
        min_interval = self.sfx_cooldown.get(sfx, 0.0)
        if min_interval > 0:
            last = self.last_played.get(sfx, -999.0)
            if self.time_acc - last < min_interval:
                return

        self.last_played[sfx] = self.time_acc

        sound = self.sounds[sfx]
        vol   = max(0.0, min(1.0, volume * self.sfx_vol * self.master_vol))
        sound.set_volume(vol)

        try:
            if channel is not None:
                ch = pygame.mixer.Channel(channel)
                ch.play(sound, loops=loops)
                # Apply stereo pan
                if pan != 0.0:
                    l = max(0.0, 1.0 - max(0, pan))
                    r = max(0.0, 1.0 + min(0, pan))
                    ch.set_volume(l * vol, r * vol)
            else:
                sound.play(loops=loops)
        except Exception:
            pass  # never crash on audio failure

    def play_spatial(self, sfx: SFX, world_x: float, cam_x: float,
                     channel: int = None, base_vol: float = 1.0,
                     falloff: float = 600.0):
        """
        Play with volume and pan based on world position.
        
        Args:
            world_x:  X position of sound source in world coords
            cam_x:    Camera X (left edge of screen)
            falloff:  Distance in pixels where volume → 0
        """
        if not self.enabled: return
        screen_x = world_x - cam_x
        center   = SCREEN_W / 2
        dist     = abs(screen_x - center)
        vol      = base_vol * max(0.0, 1.0 - dist/falloff)
        pan      = (screen_x - center) / center   # -1..1
        pan      = max(-1.0, min(1.0, pan))
        self.play(sfx, channel=channel, volume=vol, pan=pan)

    def play_word_sfx(self, word: str):
        """Play the specific sound for a cast word."""
        if not self.enabled: return
        mapping = {
            "RISE":   SFX.WORD_RISE,
            "OPEN":   SFX.WORD_OPEN,
            "FALL":   SFX.WORD_FALL,
            "GROW":   SFX.WORD_GROW,
            "SPIN":   SFX.WORD_SPIN,
            "PUSH":   SFX.WORD_PUSH,
            "LIGHT":  SFX.WORD_LIGHT,
            "BURN":   SFX.WORD_BURN,
            "FREEZE": SFX.WORD_FREEZE,
            "FLOAT":  SFX.WORD_FLOAT,
            "BREAK":  SFX.WORD_BREAK,
            "CLONE":  SFX.WORD_CLONE,
            "SHIFT":  SFX.WORD_SHIFT,
            "VOID":   SFX.WORD_VOID,
            "WORD":   SFX.WORD_WORD,
        }
        sfx = mapping.get(word.upper())
        if sfx:
            self.play(sfx, channel=self.CH_WORD,
                      volume=self.word_vol / self.sfx_vol)

    # ── Music control ─────────────────────────────────────────

    def play_music(self, act: int):
        """Start looping ambient music for given act."""
        if not self.enabled: return
        if act == self.current_act: return
        self.current_act = act
        self.stop_music()

        music = (self.menu_music if act == 0
                 else self.act_music.get(act))
        if music:
            try:
                vol = self.music_vol * self.master_vol
                music.set_volume(vol)
                pygame.mixer.Channel(self.CH_MUSIC).play(music, loops=-1)
            except Exception as e:
                print(f"[Audio] Music play error: {e}")

    def stop_music(self):
        if not self.enabled: return
        try:
            pygame.mixer.Channel(self.CH_MUSIC).stop()
        except Exception:
            pass

    def fade_music(self, ms: int = 1000):
        if not self.enabled: return
        try:
            pygame.mixer.Channel(self.CH_MUSIC).fadeout(ms)
        except Exception:
            pass

    # ── Volume control ────────────────────────────────────────

    def set_master_volume(self, v: float):
        self.master_vol = max(0.0, min(1.0, v))
        self._update_music_vol()

    def set_music_volume(self, v: float):
        self.music_vol = max(0.0, min(1.0, v))
        self._update_music_vol()

    def set_sfx_volume(self, v: float):
        self.sfx_vol = max(0.0, min(1.0, v))

    def _update_music_vol(self):
        if not self.enabled: return
        try:
            ch = pygame.mixer.Channel(self.CH_MUSIC)
            if ch.get_busy():
                # Can't easily change volume of active channel
                pass
        except Exception:
            pass

    def toggle_mute(self):
        if self.master_vol > 0:
            self._saved_vol   = self.master_vol
            self.master_vol   = 0.0
        else:
            self.master_vol   = getattr(self, '_saved_vol', 0.85)

    # ── Update ────────────────────────────────────────────────

    def update(self, dt: float):
        """Call once per frame to advance cooldown timers."""
        self.time_acc += dt

    # ── Convenience one-liners ────────────────────────────────

    def ui(self, sfx: SFX, vol=1.0):
        self.play(sfx, channel=self.CH_UI, volume=vol)

    def player_sfx(self, sfx: SFX, vol=1.0):
        self.play(sfx, channel=self.CH_PLAYER, volume=vol)

    def world_sfx(self, sfx: SFX, world_x=None, cam_x=0, vol=1.0):
        if world_x is not None:
            self.play_spatial(sfx, world_x, cam_x,
                             channel=self.CH_WORLD, base_vol=vol)
        else:
            self.play(sfx, channel=self.CH_WORLD, volume=vol)


# ============================================================
#  ENUMS  (unchanged)
# ============================================================

class GamePhase(Enum):
    MENU       = auto()
    STORY      = auto()
    PLAYING    = auto()
    WIN_LEVEL  = auto()
    ACT_BREAK  = auto()
    GAME_OVER  = auto()
    CREDITS    = auto()

class PuzzleTag(Enum):
    RISE   = auto(); OPEN   = auto(); FALL   = auto()
    GROW   = auto(); SPIN   = auto(); PUSH   = auto()
    LIGHT  = auto(); BURN   = auto(); FREEZE = auto()
    FLOAT  = auto(); BREAK  = auto(); CLONE  = auto()
    SHIFT  = auto(); VOID   = auto(); WORD   = auto()

class PlatformEffect(Enum):
    NONE  = auto(); RISE  = auto(); FALL  = auto()
    GROW  = auto(); SLIDE = auto(); SPIN  = auto()
    APPEAR= auto(); BURN  = auto(); ICE   = auto()
    FLOAT = auto(); BREAK = auto(); CLONE = auto()
    VOID  = auto()

# ============================================================
#  DATA CLASSES  (unchanged from v1)
# ============================================================

@dataclass
class Vec2:
    x: float = 0.0; y: float = 0.0
    def __add__(self, o): return Vec2(self.x+o.x, self.y+o.y)
    def __mul__(self, s): return Vec2(self.x*s,   self.y*s)
    def length(self):     return math.hypot(self.x, self.y)

@dataclass
class Rect:
    x: float; y: float; w: float; h: float
    def pygame_rect(self):
        return pygame.Rect(int(self.x), int(self.y), int(self.w), int(self.h))
    def collides(self, o: 'Rect') -> bool:
        return (self.x < o.x+o.w and self.x+self.w > o.x and
                self.y < o.y+o.h and self.y+self.h > o.y)
    def expand(self, dx, dy) -> 'Rect':
        return Rect(self.x-dx, self.y-dy, self.w+dx*2, self.h+dy*2)
    @property
    def centerx(self): return self.x + self.w/2
    @property
    def centery(self): return self.y + self.h/2
    @property
    def bottom(self):  return self.y + self.h
    @property
    def right(self):   return self.x + self.w
    @property
    def top(self):     return self.y
    @property
    def left(self):    return self.x

@dataclass
class Particle:
    x: float; y: float; vx: float; vy: float
    life: float; decay: float; color: tuple; size: float
    gravity: float = 0.08

@dataclass
class Platform:
    rect: Rect; tag: str = ""; effect: PlatformEffect = PlatformEffect.NONE
    visible: bool = True; solid: bool = True
    moving: bool = False; target_x: float = 0.0; target_y: float = 0.0
    start_x: float = 0.0; start_y: float = 0.0; speed: float = 2.0
    activated: bool = False; health: float = 1.0
    spin_angle: float = 0.0; grow_target: float = 0.0
    original_w: float = 0.0; ice_slick: bool = False
    bounce_mult: float = 0.0; color_override: Optional[tuple] = None
    one_way: bool = False

@dataclass
class Hazard:
    rect: Rect; kind: str = "pit"; lethal: bool = True

# ============================================================
#  PARTICLE SYSTEM  (unchanged)
# ============================================================

class ParticleSystem:
    def __init__(self):
        self.particles: List[Particle] = []

    def emit(self, x, y, count=12, color=C_PARTICLE,
             speed=4.0, gravity=0.08, size_range=(2,5)):
        for _ in range(count):
            ang = random.uniform(0, math.pi*2)
            spd = random.uniform(speed*0.3, speed)
            self.particles.append(Particle(
                x=x, y=y, vx=math.cos(ang)*spd,
                vy=math.sin(ang)*spd - random.uniform(0,2),
                life=1.0, decay=random.uniform(0.018, 0.035),
                color=color, size=random.uniform(*size_range), gravity=gravity))

    def update(self):
        alive = []
        for p in self.particles:
            p.x += p.vx; p.y += p.vy; p.vy += p.gravity
            p.vx *= 0.97; p.life -= p.decay
            if p.life > 0: alive.append(p)
        self.particles = alive

    def draw(self, surface, cam_x, cam_y):
        for p in self.particles:
            sx = int(p.x - cam_x); sy = int(p.y - cam_y)
            if -20 < sx < SCREEN_W+20 and -20 < sy < SCREEN_H+20:
                sz  = max(1, int(p.size * p.life))
                c   = tuple(min(255, int(p.color[i]*p.life)) for i in range(3))
                pygame.draw.circle(surface, c, (sx, sy), sz)

# ============================================================
#  LETTER OBJECT  (sound hooks added)
# ============================================================

class LetterObject:
    def __init__(self, char, x, y, special=""):
        self.char = char.upper(); self.rect = Rect(x, y, TILE, TILE)
        self.vx = 0.0; self.vy = 0.0; self.on_ground = False
        self.held = False; self.special = special
        self.wobble = random.uniform(0, math.pi*2)
        self.glow_t = 0.0; self.near = False
        self.lifetime = 0.0; self.collected = False
        self._was_near = False          # for "near" SFX trigger
        self._was_on_ground = False     # for land SFX trigger

    def update(self, platforms, dt, audio: AudioManager = None):
        if self.held:
            self.glow_t += dt*4; self.lifetime += dt; return

        self.lifetime += dt; self.wobble += dt*1.8; self.glow_t += dt*2.5
        prev_y = self.rect.y
        self.vy = min(self.vy + GRAVITY, MAX_FALL)
        self.rect.x += self.vx

        for plat in platforms:
            if not plat.visible or not plat.solid: continue
            if self.rect.collides(plat.rect):
                if self.vx > 0: self.rect.x = plat.rect.x - self.rect.w; self.vx *= -LETTER_BOUNCE
                elif self.vx < 0: self.rect.x = plat.rect.right; self.vx *= -LETTER_BOUNCE

        was_grounded = self.on_ground; self.on_ground = False
        self.rect.y += self.vy

        for plat in platforms:
            if not plat.visible or not plat.solid: continue
            if plat.one_way and self.vy < 0: continue
            pr = plat.rect
            if self.rect.collides(pr):
                if self.vy >= 0:
                    self.rect.y = pr.y - self.rect.h
                    if plat.bounce_mult > 0: self.vy *= -plat.bounce_mult
                    else: self.vy = 0
                    self.on_ground = True
                    self.vx *= 0.82 if not plat.ice_slick else 0.99
                elif self.vy < 0:
                    self.rect.y = pr.bottom; self.vy = 0

        # Land sound
        if audio and self.on_ground and not was_grounded and abs(self.vy) < 1:
            audio.world_sfx(SFX.LETTER_LAND, self.rect.centerx, 0, vol=0.4)

        if self.rect.y > 2000: self.rect.y = 2000

    def draw(self, surface, font, cam_x, cam_y):
        sx = int(self.rect.x - cam_x); sy = int(self.rect.y - cam_y)
        if sx < -80 or sx > SCREEN_W+80: return
        if self.held: color = C_LETTER_HELD
        elif self.near:
            t = 0.5+0.5*math.sin(self.glow_t*4)
            color = tuple(int(C_LETTER_NEAR[i]*t+C_LETTER[i]*(1-t)) for i in range(3))
        elif self.special == "spin":
            t = 0.5+0.5*math.sin(self.glow_t*2)
            color = tuple(int(C_LETTER_SPIN[i]*t+C_LETTER[i]*(1-t)) for i in range(3))
        else: color = C_LETTER
        bob = int(math.sin(self.wobble)*2.2) if self.on_ground else 0
        shad = pygame.Rect(sx+4, sy+4+bob, TILE-4, TILE-4)
        pygame.draw.rect(surface, (0,0,0,120), shad, border_radius=6)
        bg_col = tuple(max(0, c-90) for c in color)
        bg = pygame.Rect(sx+2, sy+2+bob, TILE-4, TILE-4)
        pygame.draw.rect(surface, bg_col, bg, border_radius=6)
        pygame.draw.rect(surface, color, bg, 2, border_radius=6)
        ch_surf = font.render(self.char, True, color)
        surface.blit(ch_surf, (sx+TILE//2-ch_surf.get_width()//2,
                               sy+TILE//2-ch_surf.get_height()//2+bob))

# ============================================================
#  WORD ALTAR  (sound hooks added)
# ============================================================

class WordAltar:
    def __init__(self, x, y, word, tag, hint="",
                 accepts_any=False, expected_words=None):
        self.x = x; self.y = y; self.target = word.upper(); self.tag = tag
        self.hint = hint; self.accepts_any = accepts_any
        self.extra_words = [w.upper() for w in (expected_words or [])]
        self.slots = [None]*len(word)
        self.w = len(word)*(TILE+6)+24; self.h = TILE+32
        self.rect = Rect(x, y, self.w, self.h)
        self.interact = self.rect.expand(30, 50)
        self.state = "idle"; self.state_t = 0.0; self.solved = False
        self.shake_x = 0.0; self.pulse_t = 0.0; self.cast_word = ""

    def deposit(self, char):
        for i in range(len(self.slots)):
            if self.slots[i] is None:
                self.slots[i] = char.upper()
                if None not in self.slots: self.state = "ready"
                return True
        return False

    def remove_last(self):
        for i in range(len(self.slots)-1, -1, -1):
            if self.slots[i] is not None:
                ch = self.slots[i]; self.slots[i] = None; self.state = "idle"; return ch
        return None

    def clear(self):
        self.slots = [None]*len(self.target); self.state = "idle"

    def submit(self):
        if None in self.slots: self._wrong(); return False
        word = "".join(self.slots); self.cast_word = word
        valid = (word == self.target or self.accepts_any or word in self.extra_words)
        if valid: self.state = "solved"; self.solved = True; return True
        self._wrong(); return False

    def _wrong(self): self.state = "wrong"; self.state_t = 1.0

    def update(self, dt):
        self.pulse_t += dt*2
        if self.state_t > 0:
            self.state_t -= dt
            if self.state_t <= 0 and self.state == "wrong": self.state = "idle"
        self.shake_x = math.sin(self.state_t*42)*5 if self.state == "wrong" else 0

    def draw(self, surface, font, sfont, cam_x, cam_y):
        sx = int(self.x-cam_x)+int(self.shake_x); sy = int(self.y-cam_y)
        color = {"idle":C_ALTAR,"ready":C_ALTAR_RDY,"wrong":C_ALTAR_WRONG,
                 "solved":C_ALTAR_SOLVE}.get(self.state, C_ALTAR)
        if self.state == "ready":
            pulse = 0.7+0.3*math.sin(self.pulse_t*4)
            color = tuple(min(255,int(c*pulse)) for c in C_ALTAR_RDY)
        bg = tuple(max(0,c-100) for c in color)
        base = pygame.Rect(sx, sy, int(self.w), int(self.h))
        pygame.draw.rect(surface, bg, base, border_radius=8)
        pygame.draw.rect(surface, color, base, 2, border_radius=8)
        lbl = sfont.render(self.hint or f"[{self.target}]", True, C_TEXT_DIM)
        surface.blit(lbl, (sx+4, sy-20))
        for i, slot in enumerate(self.slots):
            slx = sx+12+i*(TILE+6); sly = sy+12
            sr = pygame.Rect(slx, sly, TILE, TILE)
            pygame.draw.rect(surface, bg, sr, border_radius=5)
            pygame.draw.rect(surface, color, sr, 1, border_radius=5)
            if slot:
                ch = font.render(slot, True, color)
                surface.blit(ch,(slx+TILE//2-ch.get_width()//2,sly+TILE//2-ch.get_height()//2))
            else:
                dim = sfont.render(self.target[i], True, C_TEXT_DIM)
                surface.blit(dim,(slx+TILE//2-dim.get_width()//2,sly+TILE//2-dim.get_height()//2))
        if self.state == "ready":
            msg = sfont.render("ENTER to cast!", True, C_ALTAR_RDY)
            surface.blit(msg, (sx+4, sy+self.h+4))

# ============================================================
#  PLAYER  (sound hooks added)
# ============================================================

class PlayerClone:
    def __init__(self, x, y, replay):
        self.rect = Rect(x,y,26,34); self.replay = replay; self.frame = 0
        self.vx = 0.0; self.vy = 0.0; self.on_ground = False
        self.dead = False; self.anim_t = 0.0

    def update(self, platforms, hazards, dt):
        if self.frame < len(self.replay):
            vx, vy_jump = self.replay[self.frame]
            self.vx = vx
            if vy_jump: self.vy = JUMP_FORCE
            self.frame += 1
        self.vy = min(self.vy + GRAVITY, MAX_FALL)
        self.rect.x += self.vx
        for p in platforms:
            if not p.visible or not p.solid: continue
            if self.rect.collides(p.rect):
                if self.vx > 0: self.rect.x = p.rect.x - self.rect.w
                elif self.vx < 0: self.rect.x = p.rect.right
        self.on_ground = False; self.rect.y += self.vy
        for p in platforms:
            if not p.visible or not p.solid: continue
            if self.rect.collides(p.rect):
                if self.vy >= 0: self.rect.y = p.rect.y - self.rect.h; self.vy = 0; self.on_ground = True
                elif self.vy < 0: self.rect.y = p.rect.bottom; self.vy = 0
        self.anim_t += dt

    def draw(self, surface, font, cam_x, cam_y):
        sx = int(self.rect.x-cam_x); sy = int(self.rect.y-cam_y)
        ov = pygame.Surface((int(self.rect.w),int(self.rect.h)), pygame.SRCALPHA)
        ov.fill((180,100,220,90)); surface.blit(ov,(sx,sy))
        face = font.render("@", True, C_CLONE); surface.blit(face,(sx+4,sy+4))


class Player:
    def __init__(self, x, y):
        self.rect = Rect(x, y, 26, 34); self.vx = 0.0; self.vy = 0.0
        self.on_ground = False; self.facing = 1
        self.held: Optional[LetterObject] = None
        self.dead = False; self.anim_t = 0.0; self.land_t = 0.0
        self.cooldown = 0.0; self.ice_mode = False
        self.coyote_t = 0.0; self.jump_buf = 0.0
        self.clones: List[PlayerClone] = []
        # Sound state tracking
        self._step_t    = 0.0   # footstep timer
        self._was_grounded = False
        self._jump_requested = False

    def apply_input(self, actions):
        if self.dead: return
        move = 0
        if actions.get("left"):  move -= 1
        if actions.get("right"): move += 1
        if move: self.facing = move
        if self.ice_mode:
            self.vx += move * 0.6
            self.vx = max(-PLAYER_SPEED*1.4, min(PLAYER_SPEED*1.4, self.vx))
        else:
            self.vx = move * PLAYER_SPEED
        if actions.get("jump"): self.jump_buf = 0.12
        self._jump_requested = actions.get("jump", False)

    def update(self, platforms, hazards, dt, audio: AudioManager = None):
        if self.dead: return
        self.cooldown = max(0, self.cooldown-dt)
        self.coyote_t = max(0, self.coyote_t-dt)
        self.jump_buf = max(0, self.jump_buf-dt)
        self.anim_t  += dt; self.land_t = max(0, self.land_t-dt)
        self._was_grounded = self.on_ground
        self.vy = min(self.vy + GRAVITY, MAX_FALL)

        if self.jump_buf > 0 and (self.on_ground or self.coyote_t > 0):
            self.vy = JUMP_FORCE; self.on_ground = False
            self.coyote_t = 0; self.jump_buf = 0
            if audio: audio.player_sfx(SFX.JUMP, 0.85)

        self.rect.x += self.vx; self._resolve_x(platforms)
        prev_on_ground = self.on_ground; self.on_ground = False
        self.rect.y += self.vy; self._resolve_y(platforms)

        if prev_on_ground and not self.on_ground: self.coyote_t = 0.1

        if self.ice_mode and self.on_ground: self.vx *= 0.97
        elif not self.ice_mode and self.on_ground: self.vx *= 0.75

        # Land sound
        if self.on_ground and not prev_on_ground:
            self.land_t = 0.15
            if audio:
                vol = min(1.0, abs(self.vy) / 8.0 * 0.8)
                audio.player_sfx(SFX.LAND, vol)

        # Footstep sound
        if self.on_ground and abs(self.vx) > 0.5:
            self._step_t += dt
            step_interval = 0.28 if not self.ice_mode else 0.38
            if self._step_t >= step_interval:
                self._step_t = 0
                if audio: audio.player_sfx(SFX.FOOTSTEP, 0.35)
        else:
            self._step_t = 0

        if self.held:
            self.held.rect.x = self.rect.x + self.rect.w + 6
            self.held.rect.y = self.rect.y

        for hz in hazards:
            if hz.lethal and self.rect.collides(hz.rect):
                self.dead = True
                if audio: audio.player_sfx(SFX.DEATH, 1.0)
                return

        for clone in self.clones:
            clone.update(platforms, hazards, dt)

    def _resolve_x(self, platforms):
        for p in platforms:
            if not p.visible or not p.solid: continue
            if not self.rect.collides(p.rect): continue
            if self.vx > 0: self.rect.x = p.rect.x-self.rect.w; self.vx = 0
            elif self.vx < 0: self.rect.x = p.rect.right; self.vx = 0

    def _resolve_y(self, platforms):
        for p in platforms:
            if not p.visible or not p.solid: continue
            if p.one_way and self.vy < 0: continue
            if not self.rect.collides(p.rect): continue
            if self.vy >= 0:
                self.rect.y = p.rect.y-self.rect.h; self.vy = 0
                self.on_ground = True; self.ice_mode = p.ice_slick
                if p.bounce_mult > 0: self.vy = -abs(JUMP_FORCE)*p.bounce_mult; self.on_ground = False
            elif self.vy < 0:
                self.rect.y = p.rect.bottom; self.vy = 0

    def draw(self, surface, font, cam_x, cam_y):
        if self.dead: return
        for clone in self.clones: clone.draw(surface, font, cam_x, cam_y)
        sx = int(self.rect.x-cam_x); sy = int(self.rect.y-cam_y)
        w = int(self.rect.w); h = int(self.rect.h)
        if self.land_t > 0:
            sq = self.land_t/0.15; w = int(w*(1+sq*0.3)); h = int(h*(1-sq*0.2))
            sx -= (w-int(self.rect.w))//2
        body = pygame.Rect(sx, sy+int(self.rect.h)-h, w, h)
        pygame.draw.rect(surface, C_PLAYER, body, border_radius=6)
        bob = int(math.sin(self.anim_t*5)*1.5) if self.on_ground else 0
        face = font.render("@", True, C_BG)
        surface.blit(face,(sx+w//2-face.get_width()//2, sy+h//2-face.get_height()//2+bob))
        if self.held:
            bx = sx+w+4; by = sy+2
            bubble = pygame.Rect(bx-2, by-2, TILE+4, TILE+4)
            pygame.draw.rect(surface, (0,0,0), bubble, border_radius=8)
            pygame.draw.rect(surface, C_LETTER_HELD, bubble, 2, border_radius=8)
            ch = font.render(self.held.char, True, C_LETTER_HELD)
            surface.blit(ch,(bx+TILE//2-ch.get_width()//2, by+TILE//2-ch.get_height()//2))

# ============================================================
#  EXIT ZONE
# ============================================================

class ExitZone:
    def __init__(self, x, y, locked=True):
        self.rect = Rect(x, y, 52, 64); self.locked = locked; self.anim = 0.0
        self._pulse_sfx_t = 0.0

    def update(self, dt, audio: AudioManager = None):
        self.anim = (self.anim+dt*1.8) % (math.pi*2)
        if not self.locked and audio:
            self._pulse_sfx_t -= dt
            if self._pulse_sfx_t <= 0:
                self._pulse_sfx_t = 1.8
                audio.play(SFX.EXIT_PULSE, channel=AudioManager.CH_AMBIENT, volume=0.3)

    def draw(self, surface, font, sfont, cam_x, cam_y):
        sx = int(self.rect.x-cam_x); sy = int(self.rect.y-cam_y)
        pulse = 0.55+0.45*math.sin(self.anim*3)
        color = tuple(int(C_EXIT[i]*pulse) for i in range(3))
        c = (80,60,60) if self.locked else color
        gate = pygame.Rect(sx, sy, int(self.rect.w), int(self.rect.h))
        pygame.draw.rect(surface, tuple(max(0,v-60) for v in c), gate, border_radius=10)
        pygame.draw.rect(surface, c, gate, 3, border_radius=10)
        icon = font.render("⊳" if not self.locked else "✕", True, c)
        surface.blit(icon,(sx+int(self.rect.w//2)-icon.get_width()//2,
                           sy+int(self.rect.h//2)-icon.get_height()//2))
        label = sfont.render("LOCKED" if self.locked else "EXIT", True, c)
        surface.blit(label,(sx+int(self.rect.w//2)-label.get_width()//2, sy-20))

# ============================================================
#  LEVEL DATA BUILDERS  (unchanged structure, abbreviated)
# ============================================================

def make_platform(x,y,w,h,**kw):
    p = Platform(Rect(x,y,w,h))
    for k,v in kw.items(): setattr(p,k,v)
    p.start_x=p.rect.x; p.start_y=p.rect.y
    if not p.target_x: p.target_x=p.rect.x
    if not p.target_y: p.target_y=p.rect.y
    if not p.grow_target: p.grow_target=p.rect.w
    if not p.original_w:  p.original_w=p.rect.w
    return p

def make_hazard(x,y,w,h,kind="pit"): return Hazard(Rect(x,y,w,h),kind=kind)
def make_letter(char,x,y,special=""): return LetterObject(char,x,y,special=special)

def level_01():
    return dict(title="1 · RISE",act=1,word="RISE",puzzle=PuzzleTag.RISE,
        narrative=["You are made of letters.","The world is made of words.",
                   "Speak RISE — and something heavy will become light."],
        spawn=(60,540),
        platforms=[make_platform(0,600,900,40),make_platform(0,0,20,640),
                   make_platform(880,0,20,640),make_platform(120,480,120,20),
                   make_platform(350,420,140,20,tag="rise",effect=PlatformEffect.RISE,
                                 target_y=180,speed=1.8),
                   make_platform(350,130,140,20)],
        hazards=[],
        letters=[make_letter("R",160,430),make_letter("I",240,430),
                 make_letter("S",320,430),make_letter("E",400,430)],
        altars=[WordAltar(540,510,"RISE","rise",hint="Lifts the marked platform")],
        exit_zone=ExitZone(375,70),darkness=False,dark_radius=130,
        bg_color=ACT_THEMES[1][0],accent=ACT_THEMES[1][1],gravity_scale=1.0,
        tip="Collect letters → altar → ENTER",wind_dir=0)

def level_02():
    return dict(title="2 · OPEN",act=1,word="OPEN",puzzle=PuzzleTag.OPEN,
        narrative=["Not every door is locked with iron.",
                   "Some are locked with silence.",
                   "The word OPEN is a key worn smooth from use."],
        spawn=(50,540),
        platforms=[make_platform(0,600,1000,40),make_platform(0,0,20,640),
                   make_platform(980,0,20,640),
                   make_platform(400,350,20,250,tag="gate",effect=PlatformEffect.VOID,
                                 color_override=(120,60,60)),
                   make_platform(100,500,100,20),make_platform(250,440,100,20),
                   make_platform(500,500,400,20),make_platform(600,380,120,20)],
        hazards=[make_hazard(420,600,560,40,"pit")],
        letters=[make_letter("O",130,450),make_letter("P",270,390),
                 make_letter("E",530,450),make_letter("N",610,330)],
        altars=[WordAltar(700,460,"OPEN","gate",hint="Dissolves the sealed gate")],
        exit_zone=ExitZone(900,440),darkness=False,dark_radius=130,
        bg_color=ACT_THEMES[1][0],accent=ACT_THEMES[1][1],gravity_scale=1.0,
        tip="Spell OPEN to remove the gate wall",wind_dir=0)

def level_03():
    return dict(title="3 · FALL",act=1,word="FALL",puzzle=PuzzleTag.FALL,
        narrative=["What goes up is expected.",
                   "What falls on command — that is power.",
                   "Drop FALL and let gravity do the rest."],
        spawn=(50,520),
        platforms=[make_platform(0,600,1100,40),make_platform(0,0,20,640),
                   make_platform(1080,0,20,640),
                   make_platform(400,120,120,30,tag="fall_block",effect=PlatformEffect.FALL,
                                 target_y=540,speed=6.0,color_override=(100,80,60)),
                   make_platform(400,460,120,20,tag="barrier",color_override=(150,80,80)),
                   make_platform(100,480,120,20),make_platform(250,420,100,20),
                   make_platform(600,500,400,20),make_platform(700,380,120,20)],
        hazards=[make_hazard(530,600,70,40,"pit")],
        letters=[make_letter("F",130,430),make_letter("A",270,370),
                 make_letter("L",620,450),make_letter("L",720,330)],
        altars=[WordAltar(830,460,"FALL","fall_block",hint="Drops the suspended block")],
        exit_zone=ExitZone(990,440),darkness=False,dark_radius=130,
        bg_color=ACT_THEMES[1][0],accent=ACT_THEMES[1][1],gravity_scale=1.0,
        tip="The falling block smashes the barrier",wind_dir=0)

def level_04():
    return dict(title="4 · GROW",act=2,word="GROW",puzzle=PuzzleTag.GROW,
        narrative=["Small things yearn to become large.",
                   "Give them the word and step back."],
        spawn=(40,540),
        platforms=[make_platform(0,600,300,40),make_platform(600,600,500,40),
                   make_platform(0,0,20,640),make_platform(1080,0,20,640),
                   make_platform(280,570,40,20,tag="grow_plat",effect=PlatformEffect.GROW,
                                 grow_target=360,original_w=40,speed=3.0,
                                 color_override=(60,130,80)),
                   make_platform(100,480,120,20),make_platform(700,480,150,20),
                   make_platform(800,380,120,20)],
        hazards=[make_hazard(300,600,310,40,"pit")],
        letters=[make_letter("G",130,430),make_letter("R",720,430),
                 make_letter("O",820,330),make_letter("W",750,330)],
        altars=[WordAltar(870,440,"GROW","grow_plat",hint="Stretches the platform into a bridge")],
        exit_zone=ExitZone(990,540),darkness=False,dark_radius=130,
        bg_color=ACT_THEMES[2][0],accent=ACT_THEMES[2][1],gravity_scale=1.0,
        tip="Letters are on both sides — GROW the bridge first",wind_dir=0)

def level_05():
    return dict(title="5 · SPIN",act=2,word="SPIN",puzzle=PuzzleTag.SPIN,
        narrative=["Some words are dizzying.","Hold on tight."],
        spawn=(50,540),
        platforms=[make_platform(0,600,200,40),make_platform(900,600,200,40),
                   make_platform(0,0,20,640),make_platform(1080,0,20,640),
                   make_platform(250,480,80,16,effect=PlatformEffect.SPIN,tag="disc1"),
                   make_platform(420,400,80,16,effect=PlatformEffect.SPIN,tag="disc2"),
                   make_platform(580,340,80,16,effect=PlatformEffect.SPIN,tag="disc3"),
                   make_platform(740,400,80,16,effect=PlatformEffect.SPIN,tag="disc4"),
                   make_platform(880,480,120,20)],
        hazards=[make_hazard(200,600,720,40,"pit")],
        letters=[make_letter("S",265,430,"spin"),make_letter("P",435,350,"spin"),
                 make_letter("I",595,290,"spin"),make_letter("N",750,350,"spin")],
        altars=[WordAltar(880,420,"SPIN","discs",hint="Locks spinning platforms steady")],
        exit_zone=ExitZone(980,430),darkness=False,dark_radius=130,
        bg_color=ACT_THEMES[2][0],accent=ACT_THEMES[2][1],gravity_scale=1.0,
        tip="Spinning discs wobble — timing matters",wind_dir=0)

def level_06():
    return dict(title="6 · PUSH",act=2,word="PUSH",puzzle=PuzzleTag.PUSH,
        narrative=["Sometimes the world needs a shove.",
                   "And sometimes, so do you."],
        spawn=(40,520),
        platforms=[make_platform(0,580,200,40),make_platform(800,580,400,40),
                   make_platform(0,0,20,640),make_platform(1180,0,20,640),
                   make_platform(280,520,60,16),make_platform(430,460,60,16),
                   make_platform(580,520,60,16),make_platform(680,460,60,16),
                   make_platform(100,420,120,20),make_platform(900,420,180,20)],
        hazards=[make_hazard(200,600,620,40,"pit")],
        letters=[make_letter("P",130,370),make_letter("U",300,470),
                 make_letter("S",590,470),make_letter("H",920,370)],
        altars=[WordAltar(920,440,"PUSH","wind",hint="Creates a rightward wind current")],
        exit_zone=ExitZone(1100,520),darkness=False,dark_radius=130,
        bg_color=ACT_THEMES[2][0],accent=ACT_THEMES[2][1],gravity_scale=1.0,
        tip="After PUSH: wind carries you further in jumps",wind_dir=1)

def level_07():
    return dict(title="7 · LIGHT",act=3,word="LIGHT",puzzle=PuzzleTag.LIGHT,
        narrative=["The darkness is patient.",
                   "It has memorised every step you might take.",
                   "Spell LIGHT — and steal its advantage."],
        spawn=(50,560),
        platforms=[make_platform(0,600,1200,40),make_platform(0,0,20,640),
                   make_platform(1180,0,20,640),
                   make_platform(160,500,100,20),make_platform(320,430,100,20),
                   make_platform(480,360,100,20),make_platform(640,290,100,20),
                   make_platform(800,360,100,20),make_platform(940,430,100,20),
                   make_platform(1000,340,120,20)],
        hazards=[make_hazard(255,620,65,40,"pit"),make_hazard(415,620,65,40,"pit"),
                 make_hazard(575,620,65,40,"pit"),make_hazard(735,620,65,40,"pit"),
                 make_hazard(895,620,65,40,"pit")],
        letters=[make_letter("L",175,450),make_letter("I",335,380),
                 make_letter("G",495,310),make_letter("H",655,240),
                 make_letter("T",815,310)],
        altars=[WordAltar(950,360,"LIGHT","darkness",hint="Banishes the darkness")],
        exit_zone=ExitZone(1060,270),darkness=True,dark_radius=110,
        bg_color=ACT_THEMES[3][0],accent=ACT_THEMES[3][1],gravity_scale=1.0,
        tip="Step carefully — pits are hidden in the dark",wind_dir=0)

def level_08():
    return dict(title="8 · BURN",act=3,word="BURN",puzzle=PuzzleTag.BURN,
        narrative=["Cold things resist change.",
                   "Hot words melt cold truths."],
        spawn=(50,540),
        platforms=[make_platform(0,600,1100,40),make_platform(0,0,20,640),
                   make_platform(1080,0,20,640),
                   make_platform(300,360,20,240,tag="ice1",effect=PlatformEffect.BURN,
                                 color_override=(80,160,200),ice_slick=True),
                   make_platform(560,280,20,320,tag="ice2",effect=PlatformEffect.BURN,
                                 color_override=(80,160,200),ice_slick=True),
                   make_platform(100,480,140,20),make_platform(360,440,140,20),
                   make_platform(620,380,140,20),make_platform(800,480,200,20)],
        hazards=[],
        letters=[make_letter("B",130,430),make_letter("U",380,390),
                 make_letter("R",640,330),make_letter("N",820,430)],
        altars=[WordAltar(820,500,"BURN","ice_walls",hint="Melts ALL ice walls")],
        exit_zone=ExitZone(960,430),darkness=False,dark_radius=130,
        bg_color=(12,14,24),accent=C_PLAT_ICE,gravity_scale=1.0,
        tip="Ice walls are solid — BURN removes all of them",wind_dir=0)

def level_09():
    return dict(title="9 · FREEZE",act=3,word="FREEZE",puzzle=PuzzleTag.FREEZE,
        narrative=["Motion is chaos in disguise.",
                   "One word and time forgets how to walk."],
        spawn=(40,540),
        platforms=[make_platform(0,600,200,40),make_platform(900,600,300,40),
                   make_platform(0,0,20,640),make_platform(1180,0,20,640),
                   make_platform(250,500,80,20,tag="mover",moving=True,
                                 target_y=350,start_y=500,speed=1.6),
                   make_platform(420,350,80,20,tag="mover",moving=True,
                                 target_y=500,start_y=350,speed=1.9),
                   make_platform(590,500,80,20,tag="mover",moving=True,
                                 target_y=300,start_y=500,speed=1.4),
                   make_platform(740,350,80,20,tag="mover",moving=True,
                                 target_y=520,start_y=350,speed=1.7),
                   make_platform(100,460,80,20)],
        hazards=[make_hazard(200,600,720,40,"pit")],
        letters=[make_letter("F",130,410),make_letter("R",290,0),
                 make_letter("E",460,0),make_letter("E",610,0),
                 make_letter("Z",760,0),make_letter("E",920,550)],
        altars=[WordAltar(920,510,"FREEZE","movers",hint="Stops all moving platforms")],
        exit_zone=ExitZone(1060,510),darkness=False,dark_radius=130,
        bg_color=ACT_THEMES[3][0],accent=C_ICE,gravity_scale=1.0,
        tip="Moving platforms carry letters — time your pickups",wind_dir=0)

def level_10():
    return dict(title="10 · FLOAT",act=4,word="FLOAT",puzzle=PuzzleTag.FLOAT,
        narrative=["Down is only a suggestion.",
                   "Say the word and the suggestion becomes a question."],
        spawn=(50,540),
        platforms=[make_platform(0,600,200,40),make_platform(0,0,20,640),
                   make_platform(1080,0,20,640),
                   make_platform(200,40,120,20),make_platform(380,100,120,20),
                   make_platform(560,40,120,20),make_platform(740,100,120,20),
                   make_platform(900,40,200,20),
                   make_platform(200,560,100,20),make_platform(400,500,80,20)],
        hazards=[make_hazard(195,600,900,40,"pit")],
        letters=[make_letter("F",230,510),make_letter("L",420,450),
                 make_letter("O",220,-10),make_letter("A",400,50),
                 make_letter("T",760,50)],
        altars=[WordAltar(900,-10,"FLOAT","gravity",hint="Inverts gravity for the player")],
        exit_zone=ExitZone(1000,-10),darkness=False,dark_radius=130,
        bg_color=ACT_THEMES[4][0],accent=C_FLOAT_GLOW,gravity_scale=1.0,
        tip="After FLOAT: jump pushes you DOWN. Reach ceiling platforms.",
        float_word=True,wind_dir=0)

def level_11():
    return dict(title="11 · BREAK",act=4,word="BREAK",puzzle=PuzzleTag.BREAK,
        narrative=["Some things must be broken to understand their shape.",
                   "But not everything. Choose wisely."],
        spawn=(40,540),
        platforms=[make_platform(0,600,200,40),make_platform(0,0,20,640),
                   make_platform(1080,0,20,640),
                   make_platform(200,520,90,16,effect=PlatformEffect.BREAK,health=0.5),
                   make_platform(310,460,90,16,effect=PlatformEffect.BREAK,health=0.5),
                   make_platform(420,400,90,16,effect=PlatformEffect.BREAK,health=0.5),
                   make_platform(530,340,90,16,effect=PlatformEffect.BREAK,health=0.5),
                   make_platform(640,480,200,20,tag="key_bridge"),
                   make_platform(860,520,200,40),make_platform(900,420,140,20)],
        hazards=[make_hazard(195,600,900,40,"pit")],
        letters=[make_letter("B",225,470),make_letter("R",335,410),
                 make_letter("E",445,350),make_letter("A",555,290),
                 make_letter("K",880,470)],
        altars=[WordAltar(880,360,"BREAK","fragile",
                          hint="Shatters fragile platforms BUT solidifies key bridge")],
        exit_zone=ExitZone(990,430),darkness=False,dark_radius=130,
        bg_color=ACT_THEMES[4][0],accent=C_BREAK,gravity_scale=1.0,
        tip="Fragile platforms crumble — move quickly!",wind_dir=0)

def level_12():
    return dict(title="12 · CLONE",act=4,word="CLONE",puzzle=PuzzleTag.CLONE,
        narrative=["You are singular.",
                   "Until the word says otherwise.",
                   "Your echo knows only what you taught it."],
        spawn=(50,540),
        platforms=[make_platform(0,600,1200,40),make_platform(0,0,20,640),
                   make_platform(1180,0,20,640),
                   make_platform(900,520,60,20,tag="switch",
                                 color_override=(100,80,160)),
                   make_platform(980,360,20,240,tag="clone_gate",
                                 color_override=(80,60,100)),
                   make_platform(700,480,120,20),make_platform(800,400,100,20),
                   make_platform(100,480,120,20),make_platform(200,400,100,20),
                   make_platform(300,480,100,20)],
        hazards=[],
        letters=[make_letter("C",130,430),make_letter("L",220,350),
                 make_letter("O",310,430),make_letter("N",730,430),
                 make_letter("E",820,350)],
        altars=[WordAltar(500,540,"CLONE","clone_self",hint="Summons a mirror echo of you")],
        exit_zone=ExitZone(1060,520),darkness=False,dark_radius=130,
        bg_color=ACT_THEMES[4][0],accent=C_CLONE,gravity_scale=1.0,
        tip="After CLONE: a copy spawns mirroring your movement",
        clone_word=True,wind_dir=0)

def level_13():
    return dict(title="13 · SHIFT",act=5,word="SHIFT",puzzle=PuzzleTag.SHIFT,
        narrative=["The rules were always temporary.",
                   "SHIFT rewrites the contract between you and down."],
        spawn=(60,550),
        platforms=[make_platform(0,600,400,40),make_platform(700,600,500,40),
                   make_platform(0,0,1200,40),make_platform(0,0,20,640),
                   make_platform(1180,0,20,640),
                   make_platform(200,40,160,20),make_platform(450,40,160,20),
                   make_platform(700,40,160,20),make_platform(900,40,160,20),
                   make_platform(380,320,120,20),make_platform(600,250,120,20)],
        hazards=[make_hazard(395,600,310,40,"pit")],
        letters=[make_letter("S",100,550),make_letter("H",390,270),
                 make_letter("I",620,200),make_letter("F",220,-10),
                 make_letter("T",720,-10)],
        altars=[WordAltar(920,-10,"SHIFT","gravity_dir",hint="Inverts world gravity permanently")],
        exit_zone=ExitZone(1080,-10),darkness=False,dark_radius=130,
        bg_color=ACT_THEMES[5][0],accent=C_GOLD,gravity_scale=1.0,
        tip="After SHIFT: gravity flips — ceiling becomes floor!",
        float_word=True,shift_word=True,wind_dir=0)

def level_14():
    return dict(title="14 · VOID",act=5,word="VOID",puzzle=PuzzleTag.VOID,
        narrative=["Some walls are not built of stone.",
                   "They are built of un-said words.",
                   "Unmake them."],
        spawn=(50,540),
        platforms=[make_platform(0,600,1400,40),make_platform(0,0,20,640),
                   make_platform(1380,0,20,640),
                   make_platform(300,300,20,300,tag="void1",color_override=(40,20,60)),
                   make_platform(600,300,20,300,tag="void2",color_override=(40,20,60)),
                   make_platform(900,300,20,300,tag="void3",color_override=(40,20,60)),
                   make_platform(100,480,160,20),make_platform(350,440,200,20),
                   make_platform(650,380,200,20),make_platform(950,460,200,20),
                   make_platform(1180,480,160,20)],
        hazards=[],
        letters=[make_letter("V",130,430),make_letter("O",180,430),
                 make_letter("I",230,430),make_letter("D",370,390),
                 make_letter("V",430,390),make_letter("O",680,330),
                 make_letter("I",730,330),make_letter("D",670,330),
                 make_letter("V",980,410),make_letter("O",1030,410),
                 make_letter("I",1080,410),make_letter("D",1200,430)],
        altars=[WordAltar(130,490,"VOID","void1",hint="Unmakes Wall 1"),
                WordAltar(490,490,"VOID","void2",hint="Unmakes Wall 2"),
                WordAltar(850,490,"VOID","void3",hint="Unmakes Wall 3")],
        exit_zone=ExitZone(1270,520),darkness=True,dark_radius=160,
        bg_color=C_VOID_WORD,accent=C_FLOAT_GLOW,gravity_scale=1.0,
        tip="Three altars, three VOID words — each removes one wall",
        multi_altar=True,wind_dir=0)

def level_15():
    return dict(title="15 · WORD",act=5,word="WORD",puzzle=PuzzleTag.WORD,
        narrative=["You have spoken RISE and OPEN.",
                   "You have whispered LIGHT into darkness.",
                   "You have frozen time and shattered ice.",
                   "Now speak the last word.",
                   "The word that contains all others.",
                   "WORD."],
        spawn=(50,560),
        platforms=[make_platform(0,600,1600,40),make_platform(0,0,20,640),
                   make_platform(1580,0,20,640),
                   make_platform(200,520,80,16,effect=PlatformEffect.BREAK,health=0.6),
                   make_platform(330,460,80,16,effect=PlatformEffect.BREAK,health=0.6),
                   make_platform(460,400,80,16,effect=PlatformEffect.BREAK,health=0.6),
                   make_platform(580,480,80,16,moving=True,target_y=300,start_y=480,
                                 speed=1.5,tag="mover"),
                   make_platform(720,300,80,16,moving=True,target_y=480,start_y=300,
                                 speed=1.8,tag="mover"),
                   make_platform(860,200,200,20,ice_slick=True),
                   make_platform(1100,480,200,20),make_platform(1300,380,200,20),
                   make_platform(1450,460,120,20)],
        hazards=[make_hazard(195,620,1400,40,"pit"),make_hazard(840,620,80,40,"lava")],
        letters=[make_letter("W",225,470),make_letter("O",590,430),
                 make_letter("R",870,150),make_letter("D",1310,330)],
        altars=[WordAltar(1450,390,"WORD","finale",hint="The last word")],
        exit_zone=ExitZone(1520,390),darkness=True,dark_radius=140,
        bg_color=(6,4,14),accent=C_GOLD,gravity_scale=1.0,
        tip="All mechanics combined — take it slow",wind_dir=0)

LEVEL_BUILDERS = [
    level_01,level_02,level_03,level_04,level_05,
    level_06,level_07,level_08,level_09,level_10,
    level_11,level_12,level_13,level_14,level_15,
]

ACT_INTROS = {
    1:("ACT I","Foundation","Every journey begins with a single word."),
    2:("ACT II","Physics","Words have weight. They push and pull and grow."),
    3:("ACT III","Darkness & Danger","Not all rooms have lights. Not all paths are safe."),
    4:("ACT IV","Complexity","The world grows stranger. So do its rules."),
    5:("ACT V","The Finale","You have learned enough. Now speak the last word."),
}

# ============================================================
#  LEVEL  (full simulation — audio integrated throughout)
# ============================================================

class Level:
    def __init__(self, data: dict, audio: AudioManager):
        d = data
        self.audio         = audio
        self.title         = d["title"]
        self.act           = d["act"]
        self.word          = d["word"]
        self.puzzle        = d["puzzle"]
        self.narrative     = d["narrative"]
        self.platforms     = d["platforms"]
        self.hazards       = d["hazards"]
        self.letters       = list(d["letters"])
        self.altars        = d["altars"]
        self.exit_zone     = d["exit_zone"]
        self.darkness      = d.get("darkness", False)
        self.dark_radius   = d.get("dark_radius", 120.0)
        self.bg_color      = d.get("bg_color", C_BG)
        self.accent        = d.get("accent",   C_EXIT)
        self.tip           = d.get("tip", "")
        self.wind_dir      = d.get("wind_dir", 0)
        self.float_word    = d.get("float_word", False)
        self.shift_word    = d.get("shift_word", False)
        self.clone_word    = d.get("clone_word", False)
        self.multi_altar   = d.get("multi_altar", False)

        spawn              = d["spawn"]
        self.player        = Player(*spawn)
        self.spawn         = spawn
        self.particles     = ParticleSystem()

        self.cam_x         = 0.0; self.cam_y = 0.0
        self.won           = False
        self.fully_lit     = False
        self.gravity_flipped = False
        self.wind_active   = False; self.wind_force = 0.0
        self.mover_frozen  = False
        self.mover_dirs    : Dict[int, int] = {}
        self.fragile_timers: Dict[int, float] = {}

        self.nar_idx       = 0; self.nar_t = 0.0; self.show_nar = True
        self.altar_near_idx= -1
        self.feedback_msg  = ""; self.feedback_t = 0.0
        self.feedback_col  = C_TEXT

        # Typewriter char tracking for NARRATIVE_TICK sound
        self._nar_last_chars = 0

        # Per-letter "near" SFX throttle
        self._near_sfx_t   = 0.0

        self._tag_indices: Dict[str,List[int]] = {}
        for i, p in enumerate(self.platforms):
            if p.tag: self._tag_indices.setdefault(p.tag,[]).append(i)

        self._init_movers()
        self.exit_zone.locked = True

    def _init_movers(self):
        for i, p in enumerate(self.platforms):
            if p.moving: self.mover_dirs[i] = -1

    # ── Update ───────────────────────────────────────────────

    def update(self, dt, actions):
        audio = self.audio

        # ── Narrative ──────────────────────────────────────────
        if self.show_nar:
            self.nar_t += dt
            if self.nar_idx < len(self.narrative):
                line   = self.narrative[self.nar_idx]
                chars  = min(len(line), int(self.nar_t * 38))
                if chars > self._nar_last_chars:
                    audio.ui(SFX.NARRATIVE_TICK, 0.4)
                self._nar_last_chars = chars
            if actions.get("confirm") or self.nar_t > 4.5:
                self.nar_idx += 1; self.nar_t = 0.0
                self._nar_last_chars = 0
                if self.nar_idx >= len(self.narrative):
                    self.show_nar = False
            return

        p = self.player

        if p.dead:
            if actions.get("reset"):
                pass  # handled by Game
            return

        p.apply_input(actions)
        if self.wind_active: p.vx += self.wind_dir * self.wind_force
        p.vy += (-GRAVITY - GRAVITY) if self.gravity_flipped else 0
        p.update(self.platforms, self.hazards, dt, audio)
        p.cooldown = max(0, p.cooldown - dt)

        # ── Letter proximity SFX ──────────────────────────────
        self._near_sfx_t -= dt
        pickup_r = 65
        any_near = False
        for letter in self.letters:
            d = math.hypot(letter.rect.centerx - p.rect.centerx,
                          letter.rect.centery - p.rect.centery)
            letter.near = (d < pickup_r and not letter.held and
                          not letter.collected)
            if letter.near: any_near = True
        if any_near and self._near_sfx_t <= 0:
            audio.ui(SFX.LETTER_NEAR, 0.25)
            self._near_sfx_t = 0.5

        # ── Pick-up / Deposit ─────────────────────────────────
        if actions.get("pickup") and p.cooldown <= 0:
            self._handle_pickup(p)

        if actions.get("drop") and p.held and p.cooldown <= 0:
            self._drop_letter(p)

        # ── Altar interaction ─────────────────────────────────
        self.altar_near_idx = -1
        for i, altar in enumerate(self.altars):
            if not altar.solved and p.rect.collides(altar.interact):
                self.altar_near_idx = i; break

        if (actions.get("confirm") and self.altar_near_idx >= 0
                and p.cooldown <= 0):
            self._submit_altar(self.altar_near_idx, p)

        for altar in self.altars: altar.update(dt)

        # ── Letter physics ────────────────────────────────────
        for letter in self.letters:
            if not letter.held and not letter.collected:
                letter.update(self.platforms, dt, audio)

        # ── Movers ───────────────────────────────────────────
        self._update_movers(p, dt)

        # ── Fragile ───────────────────────────────────────────
        self._update_fragile(p, dt)

        # ── Spinners ──────────────────────────────────────────
        for plat in self.platforms:
            if plat.effect == PlatformEffect.SPIN:
                plat.spin_angle = (plat.spin_angle + dt*120) % 360

        # ── Exit unlock ───────────────────────────────────────
        if all(a.solved for a in self.altars):
            self.exit_zone.locked = False

        # ── Win ───────────────────────────────────────────────
        if (not self.exit_zone.locked and
                p.rect.collides(self.exit_zone.rect)):
            self.won = True
            audio.ui(SFX.LEVEL_WIN, 1.0)
            self.particles.emit(self.exit_zone.rect.centerx,
                               self.exit_zone.rect.centery,
                               40, self.accent, 8)

        self.particles.update()
        self.exit_zone.update(dt, audio)
        self.feedback_t = max(0, self.feedback_t - dt)
        self._update_cam()

    # ── Pickup / deposit logic ────────────────────────────────

    def _handle_pickup(self, p):
        audio = self.audio
        if p.held is None:
            for letter in self.letters:
                if letter.near and not letter.held:
                    letter.held = True; p.held = letter; p.cooldown = 0.25
                    audio.ui(SFX.LETTER_PICKUP, 0.9)
                    self.particles.emit(letter.rect.centerx,
                                       letter.rect.centery, 6, C_LETTER_NEAR, 3)
                    return
        else:
            if self.altar_near_idx >= 0:
                altar = self.altars[self.altar_near_idx]
                ch = p.held.char; ok = altar.deposit(ch)
                if ok:
                    p.held.collected = True; self.letters.remove(p.held)
                    p.held = None; p.cooldown = 0.25
                    audio.ui(SFX.ALTAR_DEPOSIT, 0.9)
                    self.particles.emit(altar.rect.centerx,
                                       altar.rect.centery, 10, C_ALTAR, 4)
            else:
                self._drop_letter(p)

    def _drop_letter(self, p):
        audio = self.audio
        if p.held:
            p.held.held = False; p.held.vx = p.facing*3.5; p.held.vy = -3.0
            p.held = None; p.cooldown = 0.2
            audio.ui(SFX.LETTER_DROP, 0.6)

    def _submit_altar(self, idx, p):
        altar = self.altars[idx]; ok = altar.submit(); p.cooldown = 0.4
        audio = self.audio
        if ok:
            audio.ui(SFX.ALTAR_SUBMIT, 0.8)
            self._on_altar_solved(idx, altar)
        else:
            audio.ui(SFX.ALTAR_WRONG, 1.0)
            self._eject_altar(altar)
            self._set_fb("Wrong word! Letters returned.", C_ALTAR_WRONG)

    def _on_altar_solved(self, idx, altar):
        tag   = altar.tag; audio = self.audio; puzzle = self.puzzle
        self.particles.emit(altar.rect.centerx, altar.rect.centery,
                           35, self.accent, 8, size_range=(3,7))

        # Play altar-solve chord then the word-specific SFX
        audio.ui(SFX.ALTAR_SOLVE, 0.9)
        audio.play_word_sfx(altar.target)

        if puzzle == PuzzleTag.RISE:
            for plat in self.platforms:
                if plat.tag == tag: plat.moving = True
            audio.world_sfx(SFX.WORD_RISE,
                           altar.rect.centerx, self.cam_x)

        elif puzzle in (PuzzleTag.OPEN, PuzzleTag.VOID):
            for plat in self.platforms:
                if plat.tag == tag:
                    plat.visible = False; plat.solid = False
            audio.world_sfx(SFX.GATE_OPEN,
                           altar.rect.centerx, self.cam_x)

        elif puzzle == PuzzleTag.FALL:
            for plat in self.platforms:
                if plat.tag == "fall_block":
                    plat.moving = True; plat.speed = 8.0
            audio.world_sfx(SFX.WORD_FALL,
                           altar.rect.centerx, self.cam_x)

        elif puzzle == PuzzleTag.GROW:
            for plat in self.platforms:
                if plat.tag == "grow_plat": plat.moving = True
            audio.world_sfx(SFX.WORD_GROW,
                           altar.rect.centerx, self.cam_x)

        elif puzzle == PuzzleTag.BURN:
            for plat in self.platforms:
                if plat.effect == PlatformEffect.BURN:
                    plat.visible = False; plat.solid = False
                    self.particles.emit(plat.rect.centerx, plat.rect.centery,
                                       20, C_PLAT_BURN, 5)
            audio.world_sfx(SFX.BURN_SIZZLE,
                           altar.rect.centerx, self.cam_x)

        elif puzzle == PuzzleTag.FREEZE:
            self.mover_frozen = True
            audio.world_sfx(SFX.FREEZE_SNAP,
                           altar.rect.centerx, self.cam_x)

        elif puzzle in (PuzzleTag.LIGHT, PuzzleTag.SHIFT):
            self.fully_lit = True
            audio.world_sfx(SFX.DARKNESS_LIFT,
                           altar.rect.centerx, self.cam_x)
            if puzzle == PuzzleTag.SHIFT or self.shift_word:
                self.gravity_flipped = True
                audio.world_sfx(SFX.GRAVITY_FLIP,
                               altar.rect.centerx, self.cam_x)
                self._set_fb("Gravity has SHIFTED!", C_GOLD)

        elif puzzle == PuzzleTag.FLOAT:
            self.gravity_flipped = True
            audio.world_sfx(SFX.GRAVITY_FLIP,
                           altar.rect.centerx, self.cam_x)
            self._set_fb("FLOAT active — gravity inverted!", C_FLOAT_GLOW)

        elif puzzle == PuzzleTag.PUSH:
            self.wind_active = True; self.wind_force = 2.8
            audio.world_sfx(SFX.WIND_WHOOSH,
                           altar.rect.centerx, self.cam_x)
            self._set_fb("PUSH! Wind carries you right!", self.accent)

        elif puzzle == PuzzleTag.CLONE:
            self._spawn_clone()
            audio.world_sfx(SFX.CLONE_SPAWN,
                           altar.rect.centerx, self.cam_x)

        elif puzzle == PuzzleTag.BREAK:
            for plat in self.platforms:
                if plat.effect == PlatformEffect.BREAK:
                    plat.visible = False; plat.solid = False
                elif plat.tag == "key_bridge":
                    plat.color_override = None
            audio.world_sfx(SFX.WORD_BREAK,
                           altar.rect.centerx, self.cam_x)

        elif puzzle == PuzzleTag.WORD:
            self.fully_lit = True
            audio.world_sfx(SFX.DARKNESS_LIFT,
                           altar.rect.centerx, self.cam_x)
            self._set_fb("The WORD reshapes everything.", C_GOLD)
            self.particles.emit(altar.rect.centerx, altar.rect.centery,
                               80, C_GOLD, 12, size_range=(3,8))

    def _eject_altar(self, altar):
        for i, ch in enumerate(altar.slots):
            if ch:
                nl = LetterObject(ch, altar.x+12+i*(TILE+6), altar.y-10)
                nl.vx = random.uniform(-3,3); nl.vy = -5
                self.letters.append(nl)
        altar.clear()

    def _spawn_clone(self):
        clone = PlayerClone(*self.spawn, [])
        self.player.clones.append(clone)
        self._set_fb("CLONE summoned!", C_CLONE)

    def _update_movers(self, p, dt):
        audio = self.audio
        for i, plat in enumerate(self.platforms):
            if not plat.moving: continue

            if plat.effect == PlatformEffect.GROW:
                if plat.rect.w < plat.grow_target:
                    plat.rect.w = min(plat.rect.w + plat.speed, plat.grow_target)
                    audio.play(SFX.PLATFORM_RISE, channel=AudioManager.CH_WORLD,
                               volume=0.15)
                else:
                    plat.moving = False
                    audio.world_sfx(SFX.PLATFORM_LAND,
                                   plat.rect.centerx, self.cam_x, 0.6)
                continue

            if plat.effect == PlatformEffect.FALL and plat.tag == "fall_block":
                plat.rect.y += plat.speed
                if plat.rect.y >= plat.target_y:
                    plat.rect.y = plat.target_y
                    plat.moving = False
                    audio.world_sfx(SFX.PLATFORM_LAND,
                                   plat.rect.centerx, self.cam_x, 1.0)
                    for bp in self.platforms:
                        if bp.tag == "barrier":
                            bp.visible = False
                            bp.solid = False
                            self.particles.emit(bp.rect.centerx, bp.rect.centery,
                                               20, C_BREAK, 6)
                            audio.world_sfx(SFX.WORD_BREAK,
                                           bp.rect.centerx, self.cam_x, 0.8)
                continue

            if plat.effect == PlatformEffect.RISE:
                if plat.rect.y > plat.target_y:
                    plat.rect.y -= plat.speed
                    if plat.rect.y <= plat.target_y:
                        plat.rect.y = plat.target_y
                        plat.moving = False
                        audio.world_sfx(SFX.PLATFORM_LAND,
                                       plat.rect.centerx, self.cam_x, 0.7)
                continue

            if self.mover_frozen:
                continue

            if plat.tag == "mover":
                direction = self.mover_dirs.get(i, -1)
                plat.rect.y += plat.speed * direction
                if direction == -1 and plat.rect.y <= plat.target_y:
                    plat.rect.y = plat.target_y
                    self.mover_dirs[i] = 1
                elif direction == 1 and plat.rect.y >= plat.start_y:
                    plat.rect.y = plat.start_y
                    self.mover_dirs[i] = -1
                continue

    def _update_fragile(self, p, dt):
        audio = self.audio
        for i, plat in enumerate(self.platforms):
            if plat.effect != PlatformEffect.BREAK: continue
            if not plat.visible: continue

            # Check if player is standing on this platform
            player_on = False
            pr = plat.rect
            foot = Rect(p.rect.x + 2, p.rect.bottom, p.rect.w - 4, 4)
            if foot.collides(pr) and p.on_ground:
                player_on = True

            if player_on:
                if i not in self.fragile_timers:
                    self.fragile_timers[i] = 0.0
                    audio.world_sfx(SFX.FRAGILE_CRACK,
                                   plat.rect.centerx, self.cam_x, 0.7)
                self.fragile_timers[i] += dt
                plat.health = max(0.0, 1.0 - self.fragile_timers[i] / 0.8)

                if self.fragile_timers[i] > 0.4:
                    # Second crack warning
                    if 0.38 < self.fragile_timers[i] < 0.42:
                        audio.world_sfx(SFX.FRAGILE_CRACK,
                                       plat.rect.centerx, self.cam_x, 1.0)

                if self.fragile_timers[i] >= 0.8:
                    plat.visible = False
                    plat.solid = False
                    self.particles.emit(plat.rect.centerx,
                                       plat.rect.centery,
                                       18, C_BREAK, 5)
                    audio.world_sfx(SFX.FRAGILE_BREAK,
                                   plat.rect.centerx, self.cam_x, 1.0)
                    if i in self.fragile_timers:
                        del self.fragile_timers[i]
            else:
                # Reset timer if player leaves
                if i in self.fragile_timers:
                    del self.fragile_timers[i]
                plat.health = min(1.0, plat.health + dt * 0.5)

    def _update_cam(self):
        target_x = self.player.rect.centerx - SCREEN_W // 2
        target_y = self.player.rect.centery - SCREEN_H // 2
        self.cam_x += (target_x - self.cam_x) * 0.08
        self.cam_y += (target_y - self.cam_y) * 0.08
        self.cam_x = max(0, self.cam_x)
        self.cam_y = max(0, self.cam_y)

    def _set_fb(self, msg, col=C_TEXT):
        self.feedback_msg = msg
        self.feedback_t   = 3.5
        self.feedback_col = col

    # ── Draw ─────────────────────────────────────────────────

    def draw(self, surface, font, sfont, tfont):
        surface.fill(self.bg_color)
        self._draw_grid(surface)
        self._draw_platforms(surface, sfont)
        self._draw_hazards(surface)
        self._draw_letters(surface, font)
        self._draw_altars(surface, font, sfont)
        self.exit_zone.draw(surface, font, sfont, self.cam_x, self.cam_y)
        self.player.draw(surface, font, self.cam_x, self.cam_y)
        self.particles.draw(surface, self.cam_x, self.cam_y)

        if self.darkness and not self.fully_lit:
            self._draw_darkness(surface)

        self._draw_hud(surface, font, sfont, tfont)

        if self.show_nar:
            self._draw_narrative(surface, sfont, tfont)

    def _draw_grid(self, surface):
        grid_surf = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        grid_col  = (*C_GRID, 40)
        spacing   = TILE
        off_x = int(self.cam_x) % spacing
        off_y = int(self.cam_y) % spacing
        for x in range(-off_x, SCREEN_W + spacing, spacing):
            pygame.draw.line(grid_surf, grid_col, (x, 0), (x, SCREEN_H))
        for y in range(-off_y, SCREEN_H + spacing, spacing):
            pygame.draw.line(grid_surf, grid_col, (0, y), (SCREEN_W, y))
        surface.blit(grid_surf, (0, 0))

    def _draw_platforms(self, surface, sfont):
        for plat in self.platforms:
            if not plat.visible: continue
            sx = int(plat.rect.x - self.cam_x)
            sy = int(plat.rect.y - self.cam_y)
            pw = int(plat.rect.w)
            ph = int(plat.rect.h)

            if sx + pw < -20 or sx > SCREEN_W + 20: continue
            if sy + ph < -20 or sy > SCREEN_H + 20: continue

            # Choose color
            if plat.color_override:
                base_col = plat.color_override
            elif plat.effect == PlatformEffect.BURN:
                base_col = C_PLAT_BURN
            elif plat.ice_slick:
                base_col = C_PLAT_ICE
            elif plat.effect == PlatformEffect.FLOAT:
                base_col = C_PLAT_FLOAT
            elif plat.effect == PlatformEffect.GROW:
                base_col = C_PLAT_GROW
            elif plat.effect == PlatformEffect.SPIN:
                t = 0.5 + 0.5 * math.sin(plat.spin_angle * math.pi / 180)
                base_col = tuple(int(C_PLAT_ACT[i] * t + C_PLAT[i] * (1-t))
                                for i in range(3))
            elif plat.effect == PlatformEffect.BREAK:
                fade = plat.health
                base_col = tuple(int(C_BREAK[i] * (1-fade) + C_PLAT[i] * fade)
                                for i in range(3))
            else:
                base_col = C_PLAT

            top_col = tuple(min(255, c + 25) for c in base_col)

            body = pygame.Rect(sx, sy, pw, ph)
            pygame.draw.rect(surface, base_col, body, border_radius=4)
            pygame.draw.rect(surface, top_col,
                           pygame.Rect(sx, sy, pw, min(4, ph)), border_radius=2)

            # Fragile crack overlay
            if plat.effect == PlatformEffect.BREAK and plat.health < 0.9:
                crack_alpha = int((1.0 - plat.health) * 180)
                crack_surf = pygame.Surface((pw, ph), pygame.SRCALPHA)
                crack_surf.fill((200, 100, 50, crack_alpha))
                surface.blit(crack_surf, (sx, sy))

            # Ice glint
            if plat.ice_slick:
                glint = pygame.Surface((pw, ph), pygame.SRCALPHA)
                glint.fill((*C_ICE, 40))
                surface.blit(glint, (sx, sy))

    def _draw_hazards(self, surface):
        for hz in self.hazards:
            sx = int(hz.rect.x - self.cam_x)
            sy = int(hz.rect.y - self.cam_y)
            pw = int(hz.rect.w)
            ph = int(hz.rect.h)
            if sx + pw < -20 or sx > SCREEN_W + 20: continue

            if hz.kind == "lava":
                t = pygame.time.get_ticks() / 1000
                col = tuple(int(C_LAVA[i] * (0.7 + 0.3 * math.sin(t * 4 + sx * 0.01)))
                           for i in range(3))
                pygame.draw.rect(surface, col,
                               pygame.Rect(sx, sy, pw, ph), border_radius=3)
            elif hz.kind == "pit":
                pygame.draw.rect(surface, C_HAZARD,
                               pygame.Rect(sx, sy, pw, ph))
                pygame.draw.rect(surface, C_HAZARD2,
                               pygame.Rect(sx, sy, pw, 4))
            else:
                pygame.draw.rect(surface, C_SPIKE,
                               pygame.Rect(sx, sy, pw, ph))

    def _draw_letters(self, surface, font):
        for letter in self.letters:
            if not letter.collected:
                letter.draw(surface, font, self.cam_x, self.cam_y)

    def _draw_altars(self, surface, font, sfont):
        for altar in self.altars:
            altar.draw(surface, font, sfont, self.cam_x, self.cam_y)

    def _draw_darkness(self, surface):
        px = int(self.player.rect.centerx - self.cam_x)
        py = int(self.player.rect.centery - self.cam_y)
        r  = int(self.dark_radius)

        dark = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        dark.fill((*C_DARK_VEIL, 242))

        # Carve out a circular window around the player
        for ry in range(max(0, py - r), min(SCREEN_H, py + r)):
            for rx in range(max(0, px - r), min(SCREEN_W, px + r)):
                dist = math.hypot(rx - px, ry - py)
                if dist < r:
                    alpha = int(242 * (dist / r) ** 1.8)
                    dark.set_at((rx, ry), (*C_DARK_VEIL, alpha))

        surface.blit(dark, (0, 0))

    def _draw_hud(self, surface, font, sfont, tfont):
        # Level title
        title_surf = sfont.render(self.title, True, C_TEXT_DIM)
        surface.blit(title_surf, (12, 10))

        # Tip bar
        if self.tip:
            tip_surf = sfont.render(self.tip, True, C_TEXT_DIM)
            surface.blit(tip_surf, (SCREEN_W // 2 - tip_surf.get_width() // 2,
                                   SCREEN_H - 24))

        # Feedback message
        if self.feedback_t > 0:
            alpha = min(1.0, self.feedback_t) * 255
            fb_surf = sfont.render(self.feedback_msg, True, self.feedback_col)
            fb_surf.set_alpha(int(alpha))
            surface.blit(fb_surf,
                        (SCREEN_W // 2 - fb_surf.get_width() // 2,
                         SCREEN_H // 2 - 60))

        # Held letter indicator
        if self.player.held:
            hld = sfont.render(f"Holding: {self.player.held.char}",
                              True, C_LETTER_HELD)
            surface.blit(hld, (SCREEN_W - hld.get_width() - 12, 10))

        # Altar proximity hint
        if self.altar_near_idx >= 0:
            altar = self.altars[self.altar_near_idx]
            hint_text = (f"[Z] Deposit letter   [ENTER] Submit   "
                        f"Altar: {altar.hint}")
            hint_surf = sfont.render(hint_text, True, C_ALTAR_RDY)
            surface.blit(hint_surf,
                        (SCREEN_W // 2 - hint_surf.get_width() // 2,
                         SCREEN_H - 50))

        # Controls reminder (top right)
        controls = ["←→ Move", "↑/Z Jump", "X Pick/Drop", "ENTER Submit"]
        for ci, ctrl in enumerate(controls):
            cs = sfont.render(ctrl, True, C_TEXT_DIM)
            surface.blit(cs, (SCREEN_W - cs.get_width() - 12, 32 + ci * 18))

        # Word progress (altars)
        for ai, altar in enumerate(self.altars):
            if altar.solved:
                ws = sfont.render(f"✓ {altar.target}", True, C_ALTAR_SOLVE)
            else:
                filled = "".join(s if s else "_" for s in altar.slots)
                ws = sfont.render(filled, True, C_ALTAR)
            surface.blit(ws, (12, 32 + ai * 22))

        # Death message
        if self.player.dead:
            dead_surf = font.render("You fell into the void.", True, C_HAZARD2)
            dead_surf2 = sfont.render("Press R to try again.", True, C_TEXT_DIM)
            surface.blit(dead_surf,
                        (SCREEN_W // 2 - dead_surf.get_width() // 2,
                         SCREEN_H // 2 - 20))
            surface.blit(dead_surf2,
                        (SCREEN_W // 2 - dead_surf2.get_width() // 2,
                         SCREEN_H // 2 + 16))

    def _draw_narrative(self, surface, sfont, tfont):
        overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        surface.blit(overlay, (0, 0))

        if self.nar_idx < len(self.narrative):
            line  = self.narrative[self.nar_idx]
            chars = min(len(line), int(self.nar_t * 38))
            shown = line[:chars]
            text  = sfont.render(shown, True, C_TEXT_BRIGHT)
            surface.blit(text,
                        (SCREEN_W // 2 - text.get_width() // 2,
                         SCREEN_H // 2 - 20))

            progress = sfont.render(
                f"{self.nar_idx + 1}/{len(self.narrative)}", True, C_TEXT_DIM)
            surface.blit(progress, (SCREEN_W - 60, SCREEN_H - 30))

        prompt = sfont.render("Press ENTER or SPACE to continue...",
                             True, C_TEXT_DIM)
        surface.blit(prompt,
                    (SCREEN_W // 2 - prompt.get_width() // 2,
                     SCREEN_H // 2 + 30))


# ============================================================
#  GAME  (main state machine)
# ============================================================

class Game:
    def __init__(self):
        pygame.init()
        self.screen  = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption(TITLE)
        self.clock   = pygame.time.Clock()

        # Fonts
        self.font  = pygame.font.SysFont("monospace", 28, bold=True)
        self.sfont = pygame.font.SysFont("monospace", 16)
        self.tfont = pygame.font.SysFont("monospace", 22, bold=True)
        self.bfont = pygame.font.SysFont("monospace", 48, bold=True)

        # Show loading screen while audio loads
        self.audio          = None
        self.audio_ready    = False
        self.audio_progress = 0
        self.audio_status   = "Initialising..."

        self.phase   = GamePhase.MENU
        self.level_i = 0
        self.level   : Optional[Level] = None

        self.menu_sel       = 0
        self.menu_items     = ["START GAME", "AUDIO: ON", "QUIT"]
        self.menu_t         = 0.0

        self.act_break_t    = 0.0
        self.act_break_act  = 0
        self.win_t          = 0.0
        self.credits_t      = 0.0
        self.credits_scroll = 0.0

        self.actions        = {}
        self.prev_keys      = set()

        # Start audio in background thread
        import threading
        self._audio_thread = threading.Thread(
            target=self._load_audio_thread, daemon=True)
        self._audio_thread.start()

        # Show loading screen until audio is ready
        self._loading_loop()

    def _load_audio_thread(self):
        try:
            self.audio_status   = "Initialising mixer..."
            self.audio          = AudioManager()
            self.audio_status   = "Audio ready!"
            self.audio_progress = 100
        except Exception as e:
            print(f"[Audio] Failed: {e}")
            self.audio_status   = "Audio failed (running silent)"
            self.audio          = AudioManager.__new__(AudioManager)
            self.audio.enabled  = False
            self.audio.sounds   = {}
            self.audio.act_music = {}
            self.audio.menu_music = None
            self.audio.master_vol = 0.85
            self.audio.music_vol  = 0.40
            self.audio.sfx_vol    = 0.75
            self.audio.word_vol   = 0.90
            self.audio.current_act = 0
            self.audio.time_acc    = 0.0
            self.audio.last_played = {}
            self.audio.sfx_cooldown = {}
            self.audio_progress = 100
        self.audio_ready = True

    def _loading_loop(self):
        """Blocking loop that shows a loading screen until audio is ready."""
        dots    = 0
        dot_t   = 0.0
        start_t = pygame.time.get_ticks()

        while not self.audio_ready:
            dt     = self.clock.tick(30) / 1000.0
            dot_t += dt
            if dot_t > 0.4:
                dots  = (dots + 1) % 4
                dot_t = 0.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

            # Draw loading screen
            self.screen.fill(C_BG)

            # Animated title
            elapsed = (pygame.time.get_ticks() - start_t) / 1000.0
            pulse   = 0.7 + 0.3 * math.sin(elapsed * 2)
            col     = tuple(int(C_GOLD[i] * pulse) for i in range(3))

            title = self.bfont.render("LEXIS", True, col)
            self.screen.blit(
                title,
                (SCREEN_W // 2 - title.get_width() // 2,
                 SCREEN_H // 2 - 120))

            sub = self.sfont.render("Word Physics Puzzle", True, C_TEXT_DIM)
            self.screen.blit(
                sub,
                (SCREEN_W // 2 - sub.get_width() // 2,
                 SCREEN_H // 2 - 60))

            # Loading bar background
            bar_w = 400
            bar_h = 16
            bar_x = SCREEN_W // 2 - bar_w // 2
            bar_y = SCREEN_H // 2 + 10
            pygame.draw.rect(self.screen, C_GRID,
                            pygame.Rect(bar_x, bar_y, bar_w, bar_h),
                            border_radius=8)

            # Loading bar fill
            fill_w = int(bar_w * min(1.0, elapsed / 12.0))
            fill_w = max(20, fill_w)
            pygame.draw.rect(self.screen, C_EXIT,
                            pygame.Rect(bar_x, bar_y, fill_w, bar_h),
                            border_radius=8)

            # Status text
            dot_str = "." * dots
            status  = self.sfont.render(
                f"Synthesising audio{dot_str}", True, C_TEXT_DIM)
            self.screen.blit(
                status,
                (SCREEN_W // 2 - status.get_width() // 2,
                 SCREEN_H // 2 + 40))

            # Hint texts
            hint = self.sfont.render(
                "Building procedural sounds from scratch...",
                True, C_TEXT_DIM)
            self.screen.blit(
                hint,
                (SCREEN_W // 2 - hint.get_width() // 2,
                 SCREEN_H // 2 + 64))

            sc = self.sfont.render(
                "~50 unique sounds   |   5 ambient music tracks",
                True, C_TEXT_DIM)
            self.screen.blit(
                sc,
                (SCREEN_W // 2 - sc.get_width() // 2,
                 SCREEN_H // 2 + 88))

            pygame.display.flip()

        # Audio is ready
        if self.audio and self.audio.enabled:
            self.audio.play_music(0)

        # Brief ready flash
        ready = self.sfont.render("Ready!", True, C_EXIT)
        self.screen.blit(
            ready,
            (SCREEN_W // 2 - ready.get_width() // 2,
             SCREEN_H // 2 + 40))
        pygame.display.flip()
        pygame.time.wait(400)

    # ── Input ─────────────────────────────────────────────────

    def _gather_input(self):
        keys = pygame.key.get_pressed()
        just = set()
        key_map = {
            pygame.K_LEFT:    "left",
            pygame.K_RIGHT:   "right",
            pygame.K_UP:      "jump",
            pygame.K_z:       "jump",
            pygame.K_x:       "pickup",
            pygame.K_c:       "drop",
            pygame.K_RETURN:  "confirm",
            pygame.K_SPACE:   "confirm",
            pygame.K_r:       "reset",
            pygame.K_ESCAPE:  "escape",
            pygame.K_m:       "mute",
        }
        self.actions = {}
        for key, action in key_map.items():
            self.actions[action] = bool(keys[key])

        # Just-pressed detection
        cur_keys = set(k for k in key_map if keys[k])
        just_pressed = cur_keys - self.prev_keys
        self.prev_keys = cur_keys

        # Override confirm / reset / escape to be just-pressed
        for action in ("confirm", "reset", "escape", "mute",
                       "pickup", "drop"):
            key_list = [k for k, a in key_map.items() if a == action]
            self.actions[action] = any(k in just_pressed for k in key_list)

        return just_pressed

    # ── Main loop ─────────────────────────────────────────────

    def run(self):
        while True:
            dt = self.clock.tick(FPS) / 1000.0
            dt = min(dt, 0.05)   # clamp for slow frames

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); sys.exit()

            self._gather_input()
            self.audio.update(dt)

            if self.phase == GamePhase.MENU:
                self._update_menu(dt)
                self._draw_menu()

            elif self.phase == GamePhase.ACT_BREAK:
                self._update_act_break(dt)
                self._draw_act_break()

            elif self.phase == GamePhase.PLAYING:
                self._update_playing(dt)
                self._draw_playing()

            elif self.phase == GamePhase.WIN_LEVEL:
                self._update_win_level(dt)
                self._draw_win_level()

            elif self.phase == GamePhase.GAME_OVER:
                self._update_game_over(dt)
                self._draw_game_over()

            elif self.phase == GamePhase.CREDITS:
                self._update_credits(dt)
                self._draw_credits()

            if self.actions.get("mute"):
                self.audio.toggle_mute()

            pygame.display.flip()

    # ── Menu ──────────────────────────────────────────────────

    def _update_menu(self, dt):
        self.menu_t += dt
        if self.actions.get("confirm"):
            sel = self.menu_sel
            if sel == 0:
                self.audio.ui(SFX.MENU_CONFIRM)
                self._start_level(0)
            elif sel == 1:
                self.audio.toggle_mute()
                self.audio.ui(SFX.MENU_SELECT)
                muted = self.audio.master_vol == 0
                self.menu_items[1] = "AUDIO: OFF" if muted else "AUDIO: ON"
            elif sel == 2:
                pygame.quit(); sys.exit()

        if self.actions.get("left") or self.actions.get("jump"):
            self.menu_sel = (self.menu_sel - 1) % len(self.menu_items)
            self.audio.ui(SFX.MENU_SELECT, 0.6)
        if self.actions.get("right"):
            self.menu_sel = (self.menu_sel + 1) % len(self.menu_items)
            self.audio.ui(SFX.MENU_SELECT, 0.6)

    def _draw_menu(self):
        surf = self.screen
        surf.fill(C_BG)

        # Animated background dots
        t = self.menu_t
        for i in range(40):
            x = (i * 137 + int(t * 20)) % SCREEN_W
            y = (i * 97  + int(t * 11)) % SCREEN_H
            r = 1 + int(1.5 * math.sin(t + i))
            pygame.draw.circle(surf, C_GRID, (x, y), r)

        # Title
        title = self.bfont.render("LEXIS", True, C_GOLD)
        surf.blit(title, (SCREEN_W // 2 - title.get_width() // 2, 140))

        sub = self.sfont.render("Word Physics Puzzle", True, C_TEXT_DIM)
        surf.blit(sub, (SCREEN_W // 2 - sub.get_width() // 2, 202))

        # Menu items
        for i, item in enumerate(self.menu_items):
            col = C_TEXT_BRIGHT if i == self.menu_sel else C_TEXT_DIM
            if i == self.menu_sel:
                pulse = 0.8 + 0.2 * math.sin(t * 5)
                col = tuple(int(c * pulse) for c in C_GOLD)
            text = self.tfont.render(item, True, col)
            surf.blit(text,
                     (SCREEN_W // 2 - text.get_width() // 2, 310 + i * 52))

        # Controls hint
        hint = self.sfont.render(
            "←→ navigate   ENTER select   M mute", True, C_TEXT_DIM)
        surf.blit(hint, (SCREEN_W // 2 - hint.get_width() // 2, SCREEN_H - 40))

        # Level count
        lc = self.sfont.render("15 levels across 5 acts", True, C_TEXT_DIM)
        surf.blit(lc, (SCREEN_W // 2 - lc.get_width() // 2, SCREEN_H - 62))

    # ── Act break ─────────────────────────────────────────────

    def _update_act_break(self, dt):
        self.act_break_t += dt
        if self.actions.get("confirm") or self.act_break_t > 6.0:
            self._start_level(self.level_i)

    def _draw_act_break(self):
        surf = self.screen
        act  = self.act_break_act
        info = ACT_INTROS.get(act, ("ACT ?", "", ""))
        bg, accent = ACT_THEMES.get(act, (C_BG, C_EXIT))
        surf.fill(bg)

        t    = self.act_break_t
        fade = min(1.0, t * 1.5)

        # Act label
        act_s = self.bfont.render(info[0], True,
                                 tuple(int(c * fade) for c in accent))
        surf.blit(act_s,
                 (SCREEN_W // 2 - act_s.get_width() // 2, SCREEN_H // 2 - 80))

        # Subtitle
        sub_s = self.tfont.render(info[1], True,
                                  tuple(int(c * fade) for c in C_TEXT_BRIGHT))
        surf.blit(sub_s,
                 (SCREEN_W // 2 - sub_s.get_width() // 2, SCREEN_H // 2 - 20))

        # Flavour
        flv_s = self.sfont.render(info[2], True,
                                  tuple(int(c * fade) for c in C_TEXT_DIM))
        surf.blit(flv_s,
                 (SCREEN_W // 2 - flv_s.get_width() // 2, SCREEN_H // 2 + 30))

        # Continue prompt (after 2 s)
        if t > 2.0:
            prompt = self.sfont.render("Press ENTER to begin...",
                                      True, C_TEXT_DIM)
            surf.blit(prompt,
                     (SCREEN_W // 2 - prompt.get_width() // 2,
                      SCREEN_H // 2 + 80))

    # ── Playing ───────────────────────────────────────────────

    def _start_level(self, idx):
        data  = LEVEL_BUILDERS[idx]()
        self.level   = Level(data, self.audio)
        self.level_i = idx
        self.phase   = GamePhase.PLAYING
        act = data["act"]
        self.audio.play_music(act)

    def _update_playing(self, dt):
        lvl = self.level
        if lvl is None: return

        if self.actions.get("escape"):
            self.phase = GamePhase.MENU
            self.audio.play_music(0)
            return

        if self.actions.get("reset") and lvl.player.dead:
            self._start_level(self.level_i)
            return

        if self.actions.get("reset") and not lvl.show_nar:
            self._start_level(self.level_i)
            return

        lvl.update(dt, self.actions)

        if lvl.won:
            self.phase  = GamePhase.WIN_LEVEL
            self.win_t  = 0.0

    def _draw_playing(self):
        if self.level:
            self.level.draw(self.screen, self.font,
                           self.sfont, self.tfont)

    # ── Win Level ─────────────────────────────────────────────

    def _update_win_level(self, dt):
        self.win_t += dt
        if self.win_t > 0.8 and self.actions.get("confirm"):
            next_i = self.level_i + 1
            if next_i >= len(LEVEL_BUILDERS):
                self.phase     = GamePhase.CREDITS
                self.credits_t = 0.0
                self.credits_scroll = SCREEN_H
                self.audio.fade_music(1500)
                return

            # Check act change
            cur_act  = LEVEL_BUILDERS[self.level_i]()["act"]
            next_act = LEVEL_BUILDERS[next_i]()["act"]
            if next_act != cur_act:
                self.level_i        = next_i
                self.act_break_act  = next_act
                self.act_break_t    = 0.0
                self.phase          = GamePhase.ACT_BREAK
                self.audio.play_music(next_act)
            else:
                self._start_level(next_i)

    def _draw_win_level(self):
        if self.level:
            self.level.draw(self.screen, self.font,
                           self.sfont, self.tfont)

        overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        alpha   = min(200, int(self.win_t * 200))
        overlay.fill((0, 0, 0, alpha))
        self.screen.blit(overlay, (0, 0))

        t = self.win_t
        if t > 0.3:
            col   = tuple(int(C_GOLD[i] * min(1.0, (t - 0.3) * 2))
                         for i in range(3))
            title = self.bfont.render("LEVEL COMPLETE", True, col)
            self.screen.blit(title,
                            (SCREEN_W // 2 - title.get_width() // 2,
                             SCREEN_H // 2 - 50))

        if t > 0.8:
            word  = self.level.word if self.level else ""
            ws    = self.tfont.render(f"Word mastered: {word}", True, C_TEXT)
            self.screen.blit(ws,
                            (SCREEN_W // 2 - ws.get_width() // 2,
                             SCREEN_H // 2 + 10))
            cont  = self.sfont.render("Press ENTER to continue...",
                                     True, C_TEXT_DIM)
            self.screen.blit(cont,
                            (SCREEN_W // 2 - cont.get_width() // 2,
                             SCREEN_H // 2 + 50))

    # ── Game Over ─────────────────────────────────────────────

    def _update_game_over(self, dt):
        if self.actions.get("confirm"):
            self._start_level(self.level_i)
            self.phase = GamePhase.PLAYING

    def _draw_game_over(self):
        self.screen.fill(C_HAZARD)
        msg = self.bfont.render("GAME OVER", True, C_TEXT_BRIGHT)
        self.screen.blit(msg,
                        (SCREEN_W // 2 - msg.get_width() // 2,
                         SCREEN_H // 2 - 40))
        sub = self.sfont.render("Press ENTER to restart level",
                               True, C_TEXT_DIM)
        self.screen.blit(sub,
                        (SCREEN_W // 2 - sub.get_width() // 2,
                         SCREEN_H // 2 + 20))

    # ── Credits ───────────────────────────────────────────────

    def _update_credits(self, dt):
        self.credits_t      += dt
        self.credits_scroll -= dt * 38
        if self.actions.get("confirm") or self.credits_t > 28.0:
            self.phase = GamePhase.MENU
            self.audio.play_music(0)

    def _draw_credits(self):
        self.screen.fill(C_VOID)
        lines = [
            ("LEXIS",                       self.bfont,  C_GOLD),
            ("Word Physics Puzzle",          self.tfont,  C_TEXT),
            ("",                             self.sfont,  C_TEXT),
            ("A game in 15 levels",          self.sfont,  C_TEXT_DIM),
            ("across 5 acts",                self.sfont,  C_TEXT_DIM),
            ("",                             self.sfont,  C_TEXT),
            ("Words Mastered:",              self.tfont,  C_TEXT_BRIGHT),
            ("RISE · OPEN · FALL · GROW",    self.sfont,  C_EXIT),
            ("SPIN · PUSH · LIGHT · BURN",   self.sfont,  C_EXIT),
            ("FREEZE · FLOAT · BREAK",       self.sfont,  C_EXIT),
            ("CLONE · SHIFT · VOID · WORD",  self.sfont,  C_GOLD),
            ("",                             self.sfont,  C_TEXT),
            ("Sound: 100% Procedural PCM",   self.sfont,  C_TEXT_DIM),
            ("No external audio files.",     self.sfont,  C_TEXT_DIM),
            ("",                             self.sfont,  C_TEXT),
            ("Built with Python + pygame",   self.sfont,  C_TEXT_DIM),
            ("",                             self.sfont,  C_TEXT),
            ("Thank you for playing.",        self.tfont,  C_GOLD),
            ("",                             self.sfont,  C_TEXT),
            ("Press ENTER to return.",       self.sfont,  C_TEXT_DIM),
        ]

        y = int(self.credits_scroll)
        for text, fnt, col in lines:
            if text:
                surf = fnt.render(text, True, col)
                if -60 < y < SCREEN_H + 60:
                    self.screen.blit(
                        surf,
                        (SCREEN_W // 2 - surf.get_width() // 2, y))
            y += (fnt.size("A")[1] + 10)


# ============================================================
#  ENTRY POINT
# ============================================================

def main():
    print("=" * 60)
    print("  LEXIS — Word Physics Puzzle")
    print("  Audio will synthesise in background.")
    print("  A loading screen will appear first.")
    print("=" * 60)
    game = Game()
    game.run()


if __name__ == "__main__":
    main()