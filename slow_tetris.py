import random
import pygame #pip install pygame-ce

# settings
COLS, ROWS = 10, 20
CELL_SIZE = 32
WIDTH, HEIGHT = COLS * CELL_SIZE, ROWS * CELL_SIZE
FPS = 60
FALL_DELAY_MS = 800

BG_COLOR = (20, 20, 28)
GRID_COLOR = (40, 40, 52)
TEXT_COLOR = (240, 240, 240)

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


def draw(screen, grid, shape, color, px, py, score, game_over, font):
    screen.fill(BG_COLOR)

    # draw grid and placed blocks
    for r in range(ROWS):
        for c in range(COLS):
            rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            if grid[r][c] != 0:
                pygame.draw.rect(screen, grid[r][c], rect.inflate(-2, -2))
            pygame.draw.rect(screen, GRID_COLOR, rect, 1)

    # draw current block
    if not game_over:
        for r, row in enumerate(shape):
            for c, val in enumerate(row):
                if val:
                    rect = pygame.Rect((px + c) * CELL_SIZE, (py + r) * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                    pygame.draw.rect(screen, color, rect.inflate(-2, -2))

    # score & game over 
    score_surf = font.render(f"Score: {score}", True, TEXT_COLOR)
    screen.blit(score_surf, (8, 8))

    if game_over:
        over_surf = font.render("GAME OVER (R = Neustart)", True, (255, 90, 90))
        rect = over_surf.get_rect(center=(WIDTH // 2, HEIGHT // 2))
        screen.blit(over_surf, rect)

    pygame.display.flip()


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Slow Tetris")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 20, bold=True)

    grid = [[0] * COLS for _ in range(ROWS)]
    shape, color, px, py = spawn_piece()
    fall_timer = 0
    score = 0
    game_over = False

    while True:
        dt = clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

            if event.type == pygame.KEYDOWN:
                if game_over:
                    if event.key == pygame.K_r:
                        grid = [[0] * COLS for _ in range(ROWS)]
                        shape, color, px, py = spawn_piece()
                        fall_timer, score, game_over = 0, 0, False
                    continue

                if event.key == pygame.K_LEFT and is_valid(grid, shape, px - 1, py):
                    px -= 1
                elif event.key == pygame.K_RIGHT and is_valid(grid, shape, px + 1, py):
                    px += 1
                elif event.key == pygame.K_DOWN and is_valid(grid, shape, px, py + 1):
                    py += 1
                    fall_timer = 0
                elif event.key == pygame.K_UP:
                    rotated = rotate(shape)
                    for dx in (0, -1, 1):  # Einfacher Wall-Kick
                        if is_valid(grid, rotated, px + dx, py):
                            shape, px = rotated, px + dx
                            break
                elif event.key == pygame.K_SPACE:  # Hard Drop
                    while is_valid(grid, shape, px, py + 1):
                        py += 1
                    fall_timer = FALL_DELAY_MS

        if not game_over:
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
                        game_over = True

        draw(screen, grid, shape, color, px, py, score, game_over, font)


if __name__ == "__main__":
    main()