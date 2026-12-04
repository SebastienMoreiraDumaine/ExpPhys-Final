import pygame
import numpy as np
from synth import build_wave, build_sustained
from instruments import PIANO, VIOLIN
from config import SAMPLE_RATE, KEY_NOTES, SHARP_NOTES, KEY_NAMES, SHARP_NAMES

pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 512)   # must come BEFORE pygame.init()
pygame.init()
pygame.mixer.set_num_channels(32)                  # allow many notes at once (default is 8)


#Variables for display
HEIGHT, WIDTH = 500, 800
BG_COLOR = (10, 50, 30)
TEXT_COLOR = (240, 240, 255)
RAINBOW = [
    (255, 80, 80),    # red
    (255, 160, 60),   # orange
    (255, 230, 80),   # yellow
    (100, 220, 100),  # green
    (80, 160, 255),   # blue
    (180, 100, 255),  # purple
]
TITLE_ART = r"""
 ____  __   __ _  __ _____ __   __
|  _ \ \ \ / /| |/ /| ____|\ \ / /
| |_) | \ V / | ' / |  _|   \ V /
|  __/   | |  | . \ | |___   | |
|_|      |_|  |_|\_\|_____|  |_|

"""
small_font = pygame.font.SysFont(('tahoma'), 26, bold=True)
mono_font = pygame.font.SysFont("consolas", 28, bold=True)

def draw_centered(text, font, color, y):
    surface = font.render(text, True, color)
    rect = surface.get_rect(center=(WIDTH // 2, y))
    screen.blit(surface, rect)


def draw_ascii(art, font, top):
    lines = art.strip("\n").split("\n")
    line_height = font.get_linesize()
    block_width = max(font.size(line)[0] for line in lines)
    left = (WIDTH - block_width) // 2

    for i, line in enumerate(lines):
        y = top + i * line_height
        surface = font.render(line, True, RAINBOW[i % len(RAINBOW)])
        screen.blit(surface, (left, y))

#Setup audio

def pykey_sound(wave):
    samples = (wave * 32767).astype(np.int16)
    samples = np.column_stack([samples, samples])
    sound = pygame.sndarray.make_sound(samples)
    return sound

INSTRUMENTS = {
    "piano":  {"profiles": PIANO,
               "builder": lambda f, r, a: build_wave(f, r, a, duration=4.0),
               "release_ms": 150},
    "violin": {"profiles": VIOLIN,
               "builder": build_sustained,
               "release_ms": 200},
}


def make_sounds(name):
    profiles = INSTRUMENTS[name]["profiles"]
    build = INSTRUMENTS[name]["builder"]
    sounds = {key: pykey_sound(build(freq, *profiles[KEY_NAMES[key]]))
              for key, freq in KEY_NOTES.items()}
    sharp_sounds = {key: pykey_sound(build(freq, *profiles[SHARP_NAMES[key]]))
                    for key, freq in SHARP_NOTES.items()}
    return sounds, sharp_sounds


ALL_SOUNDS = {name: make_sounds(name) for name in INSTRUMENTS}
instrument = "piano"     # current instrument
active = {}              # key name -> channel of the note currently held down

#Window Setup

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("PyKey")
clock = pygame.time.Clock()


#Game loop

running = True
state = "title"


while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.KEYDOWN:
            if state == "title":
                if event.key == pygame.K_RETURN:
                    state = "menu"
            elif state == "menu":
                key = pygame.key.name(event.key)
                shift = event.mod & pygame.KMOD_SHIFT
                if event.key == pygame.K_ESCAPE:
                    state = "title"
                elif key == "p":
                    instrument = "piano"
                elif key == "v":
                    instrument = "violin"
                else:
                    sounds, sharp_sounds = ALL_SOUNDS[instrument]
                    sound = sharp_sounds.get(key) if shift else sounds.get(key)
                    if sound is not None:
                        if key in active:            # key pressed again: restart the note
                            active[key].stop()
                        channel = sound.play()       # start the note...
                        if channel is not None:
                            active[key] = channel    # ...and remember where it plays

        elif event.type == pygame.KEYUP and state == "menu":
            key = pygame.key.name(event.key)
            if key in active:                        # key let go: fade the note out
                active.pop(key).fadeout(INSTRUMENTS[instrument]["release_ms"])

    if state == "title":
        screen.fill(BG_COLOR)
        draw_centered("Welcome to", small_font, TEXT_COLOR, 90)
        draw_ascii(TITLE_ART, mono_font, 130)
        draw_centered("Press ENTER to continue", small_font, TEXT_COLOR, 400)

    elif state == "menu":
        screen.fill(BG_COLOR)
        draw_centered(f"Instrument: {instrument.upper()}", small_font, TEXT_COLOR, 200)
        draw_centered("P = piano    V = violin    Esc = back", small_font, TEXT_COLOR, 260)
        draw_centered("Keys 1-0 = notes    Shift = sharps    Hold to sustain",
                      small_font, TEXT_COLOR, 320)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()