import random
import pygame #pip install pygame-ce

# settings
COLS, ROWS = 10, 20
CELL_SIZE = 32
WIDTH, HEIGHT = COLS * CELL_SIZE, ROWS * CELL_SIZE
FPS = 60
FALL_DELAY_MS = 800
ROUND_TIME_MS = 120000

BG_COLOR = (20, 20, 28)
GRID_COLOR = (40, 40, 52)
TEXT_COLOR = (240, 240, 240)
ACCENT_COLOR = (0, 220, 220)

SHAPES = [
    ([[1, 1, 1, 1]], (0, 220, 220)),          # I
    ([[1, 1], [1, 1]], (235, 220, 40)),       # O
    ([[0, 1, 0], [1, 1, 1]], (165, 60, 235)), # T
    ([[0, 1, 1], [1, 1, 0]], (60, 210, 90)),  # S
    ([[1, 1, 0], [0, 1, 1]], (230, 65, 65)),  # Z
    ([[1, 0, 0], [1, 1, 1]], (55, 115, 235)), # J
    ([[0, 0, 1], [1, 1, 1]], (240, 145, 40)), # L
]

# rotate block
def rotate(shape):
    return [list(row) for row in zip(*shape[::-1])]

# check if position is valid
def is_valid(grid, shape, x, y):
    for r, row in enumerate(shape):
        for c, val in enumerate(row):
            if val:
                nx, ny = x + c, y + r
                if nx < 0 or nx >= COLS or ny >= ROWS:
                    return False
                if ny >= 0 and grid[ny][nx] != 0:
                    return False
    return True


def lock_piece(grid, shape, color, x, y):
    for r, row in enumerate(shape):
        for c, val in enumerate(row):
            if val and 0 <= y + r < ROWS:
                grid[y + r][x + c] = color


def clear_lines(grid):
    remaining = [row for row in grid if any(cell == 0 for cell in row)]
    cleared = ROWS - len(remaining)
    new_rows = [[0] * COLS for _ in range(cleared)]
    return new_rows + remaining, cleared


def spawn_piece():
    shape, color = random.choice(SHAPES)
    x = COLS // 2 - len(shape[0]) // 2
    y = 0
    return [row[:] for row in shape], color, x, y


def draw_centered_text(screen, text, font, color, y_offset=0):
    surf = font.render(text, True, color)
    rect = surf.get_rect(center=(WIDTH // 2, HEIGHT // 2 + y_offset))
    screen.blit(surf, rect)


def draw_start_screen(screen, title_font, font):
    screen.fill(BG_COLOR)
    draw_centered_text(screen, "SLOW TETRIS", title_font, ACCENT_COLOR, -60)
    draw_centered_text(screen, "Steuerung:", font, TEXT_COLOR, 0)
    draw_centered_text(screen, "Links / Rechts: Bewegen", font, (180, 180, 195), 30)
    draw_centered_text(screen, "Oben: Drehen", font, (180, 180, 195), 55)
    draw_centered_text(screen, "Drücke LEERTASTE zum Starten", font, (60, 210, 90), 120)
    pygame.display.flip()


def draw_game_over_screen(screen, title_font, font, score):
    screen.fill(BG_COLOR)
    draw_centered_text(screen, "GAME OVER", title_font, (255, 90, 90), -50)
    draw_centered_text(screen, f"Finaler Score: {score}", font, TEXT_COLOR, 10)
    draw_centered_text(screen, "Drücke R für Neustart", font, (180, 180, 195), 60)
    pygame.display.flip()


def draw_game(screen, grid, shape, color, px, py, score, font):
    screen.fill(BG_COLOR)

    # draw grid and placed blocks
    for r in range(ROWS):
        for c in range(COLS):
            rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            if grid[r][c] != 0:
                pygame.draw.rect(screen, grid[r][c], rect.inflate(-2, -2))
            pygame.draw.rect(screen, GRID_COLOR, rect, 1)

    # draw current block
    for r, row in enumerate(shape):
        for c, val in enumerate(row):
            if val:
                rect = pygame.Rect((px + c) * CELL_SIZE, (py + r) * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                pygame.draw.rect(screen, color, rect.inflate(-2, -2))

    # score
    score_surf = font.render(f"Score: {score}", True, TEXT_COLOR)
    screen.blit(score_surf, (8, 8))

    pygame.display.flip()


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Slow Tetris")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 18, bold=True)
    title_font = pygame.font.SysFont("consolas", 34, bold=True)

    state = "START"

    grid = [[0] * COLS for _ in range(ROWS)]
    shape, color, px, py = spawn_piece()
    fall_timer = 0
    round_timer = 0
    score = 0

    def reset_game():
        nonlocal grid, shape, color, px, py, fall_timer, round_timer, score, state
        grid = [[0] * COLS for _ in range(ROWS)]
        shape, color, px, py = spawn_piece()
        fall_timer = 0
        round_timer = 0
        score = 0
        state = "PLAYING"

    while True:
        dt = clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

            if event.type == pygame.KEYDOWN:
                if state == "START":
                    if event.key in (pygame.K_SPACE, pygame.K_RETURN):
                        reset_game()

                elif state == "GAME_OVER":
                    if event.key == pygame.K_r:
                        reset_game()

                elif state == "PLAYING":
                    if event.key == pygame.K_LEFT and is_valid(grid, shape, px - 1, py):
                        px -= 1
                    elif event.key == pygame.K_RIGHT and is_valid(grid, shape, px + 1, py):
                        px += 1
                    elif event.key == pygame.K_UP:
                        rotated = rotate(shape)
                        for dx in (0, -1, 1):
                            if is_valid(grid, rotated, px + dx, py):
                                shape, px = rotated, px + dx
                                break

        if state == "START":
            draw_start_screen(screen, title_font, font)

        elif state == "PLAYING":
            # hidden timer
            round_timer += dt
            if round_timer >= ROUND_TIME_MS:
                state = "GAME_OVER"
                continue

            # blocks falling
            fall_timer += dt
            if fall_timer >= FALL_DELAY_MS:
                fall_timer = 0
                if is_valid(grid, shape, px, py + 1):
                    py += 1
                else:
                    lock_piece(grid, shape, color, px, py)
                    grid, cleared = clear_lines(grid)
                    score += cleared
                    shape, color, px, py = spawn_piece()
                    if not is_valid(grid, shape, px, py):
                        state = "GAME_OVER"

            draw_game(screen, grid, shape, color, px, py, score, font)

        elif state == "GAME_OVER":
            draw_game_over_screen(screen, title_font, font, score)


if __name__ == "__main__":
    main()