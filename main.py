import pygame
import numpy as np
from synth import make_note, build_wave
from instruments import PIANO
from config import SAMPLE_RATE, KEY_NOTES, SHARP_NOTES, KEY_NAMES, SHARP_NAMES
pygame.init()
pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 512)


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

sounds = {key: pykey_sound(build_wave(freq, *PIANO[KEY_NAMES[key]]))
          for key, freq in KEY_NOTES.items()}
sharp_sounds = {key: pykey_sound(build_wave(freq, *PIANO[SHARP_NAMES[key]]))
                for key, freq in SHARP_NOTES.items()}
"""

1. QUANTIZATION: make_note returns floats in [-1, 1], but 16-bit audio
    stores integers in [-32768, 32767]. Multiplying by 32767 maps the
    float range onto the integer range, and .astype(np.int16) converts
    the type. (32767 rather than 32768 so +1.0 doesn't overflow.)
    16 bits gives 2^16 = 65536 levels, a dynamic range of about
    20*log10(65536) ~ 96 dB.

2. MONO -> STEREO: the wave is a single column (mono), but the mixer
    was set to stereo, so it expects an array of shape (N, 2):
    one column per ear. np.column_stack places two copies side by side,
    so both ears get the identical signal and the note sounds centered.

3. pygame.sndarray.make_sound wraps the array in a Sound object
    that can be played with .play().
"""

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
                 if shift and key in sharp_sounds:
                     sharp_sounds[key].play()
                 elif not shift and key in sounds:
                     sounds[key].play()
                
    if state == "title":
        screen.fill(BG_COLOR)
        draw_centered("Welcome to", small_font, TEXT_COLOR, 90)
        draw_ascii(TITLE_ART, mono_font, 130)
        draw_centered("Press ENTER to continue", small_font, TEXT_COLOR, 400)

    elif state == "menu":
        screen.fill(BG_COLOR)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()