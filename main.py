import pygame
import random
from collections import deque

# ===========================
# Configurações
# ===========================
GRID_W, GRID_H = 24, 24
CELL = 24
SPEED = 16
MARGIN = 2

BG_COLOR = (18, 18, 18)
SNAKE_COLOR = (42, 199, 73)
HEAD_COLOR = (22, 255, 120)
FOOD_COLOR = (255, 99, 71)
GRID_COLOR = (34, 34, 34)
TEXT_COLOR = (220, 220, 220)

DIRS = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}
DIR_ORDER = ["UP", "RIGHT", "DOWN", "LEFT"]

CORNERS = [(0,0), (GRID_W-1,0), (0,GRID_H-1), (GRID_W-1,GRID_H-1)]

# ===========================
# Helpers de grid
# ===========================
def in_bounds(x, y):
    return 0 <= x < GRID_W and 0 <= y < GRID_H

def add(p, d):
    return (p[0] + d[0], p[1] + d[1])

def manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def nearest_corner(p):
    best = None
    bd = 1e9
    for c in CORNERS:
        d = manhattan(p, c)
        if d < bd:
            bd = d
            best = c
    return best, bd

def near_same_corner(recent_heads, radius=2, min_hits=6):
    """
    Retorna (corner, True/False) se a maioria das últimas posições
    ficar dentro de um raio Manhattan 'radius' do MESMO canto.
    """
    if len(recent_heads) < min_hits:
        return None, False
    counts = {}
    for p in recent_heads:
        c, d = nearest_corner(p)
        if d <= radius:
            counts[c] = counts.get(c, 0) + 1
    if not counts:
        return None, False
    corner, hits = max(counts.items(), key=lambda x: x[1])
    return corner, hits >= min_hits

# ===========================
# Busca, simulação e métricas
# ===========================
def bfs_path(start, goal, snake_body, allow_tail=True):
    body_set = set(snake_body)
    if allow_tail and len(snake_body) > 0:
        body_set.remove(snake_body[-1])

    q = deque([start])
    prev = {start: None}

    while q:
        cur = q.popleft()
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            path.reverse()
            return path

        for d in DIRS.values():
            nx, ny = cur[0] + d[0], cur[1] + d[1]
            nxt = (nx, ny)
            if not in_bounds(nx, ny): continue
            if nxt in body_set: continue
            if nxt not in prev:
                prev[nxt] = cur
                q.append(nxt)
    return None

def flood_fill_area(start, snake_body, allow_tail=True):
    body_set = set(snake_body)
    if allow_tail and len(snake_body) > 0:
        body_set.remove(snake_body[-1])

    if start in body_set or not in_bounds(*start):
        return 0

    seen = {start}
    q = deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy in DIRS.values():
            nx, ny = x + dx, y + dy
            if not in_bounds(nx, ny): continue
            p = (nx, ny)
            if p in seen or p in body_set: continue
            seen.add(p)
            q.append(p)
    return len(seen)

def simulate_next_state(snake, next_cell, food):
    new_snake = deque(snake)
    new_snake.appendleft(next_cell)
    grew = (next_cell == food)
    if not grew:
        new_snake.pop()
    return new_snake, grew

def path_to_tail_exists_after_move(snake, next_cell, food):
    new_snake, _ = simulate_next_state(snake, next_cell, food)
    head = new_snake[0]
    tail = new_snake[-1]
    path = bfs_path(head, tail, list(new_snake), allow_tail=True)
    return path is not None

def free_degree(cell, snake_after, allow_tail=True):
    """
    Conta quantos vizinhos (4-dir) ficam livres APÓS o movimento,
    considerando o corpo da cobra simulada.
    """
    body_set = set(snake_after)
    if allow_tail and len(snake_after) > 0:
        body_set.remove(snake_after[-1])
    deg = 0
    for dx, dy in DIRS.values():
        nx, ny = cell[0] + dx, cell[1] + dy
        if not in_bounds(nx, ny):
            continue
        if (nx, ny) in body_set:
            continue
        deg += 1
    return deg

# ===========================
# Decisão com anti-loop e anti-canto
# ===========================
def choose_ai_move(head, food, snake, head_history):
    body = list(snake)
    body_no_tail = set(body[:-1])

    # Detecta “stuck no canto”
    corner, stuck_corner = near_same_corner(head_history, radius=2, min_hits=6)

    last_head = head_history[-1] if head_history else None
    recent_heads = set(head_history)

    # 1) movimentos possíveis imediatos
    candidates = []
    for name in DIR_ORDER:
        d = DIRS[name]
        nxt = add(head, d)
        if not in_bounds(*nxt):
            continue

        will_eat = (nxt == food)
        if will_eat:
            if nxt in set(body):
                continue
        else:
            if nxt in body_no_tail:
                continue

        candidates.append((d, nxt, will_eat))

    if not candidates:
        return DIRS["UP"]

    # 2) manter caminho até a cauda após o passo
    safe_moves = []
    for d, nxt, will_eat in candidates:
        if path_to_tail_exists_after_move(body, nxt, food):
            safe_moves.append((d, nxt, will_eat))

    # função de score comum (com penalidades anti-loop + anti-canto + grau)
    def score_move(d, nxt, will_eat):
        new_snake, grew = simulate_next_state(body, nxt, food)
        new_head = new_snake[0]
        allow_tail = not grew

        area = flood_fill_area(new_head, list(new_snake), allow_tail=allow_tail)
        path_f = bfs_path(new_head, food, list(new_snake), allow_tail=allow_tail)
        dist_food = len(path_f) if path_f else 10**9

        # Anti-loop: evitar voltar para a casa anterior e revisitar histórico
        anti_back = 1 if (last_head is not None and nxt == last_head) else 0
        in_recent = 1 if nxt in recent_heads else 0

        # Anti-canto: se “stuck no canto”, dar bônus para AUMENTAR distância do canto
        corner_bonus = 0
        corner_penalty = 0
        deg = free_degree(new_head, list(new_snake), allow_tail=allow_tail)

        if stuck_corner:
            dist_now = manhattan(head, corner)
            dist_next = manhattan(nxt, corner)
            # bônus por se afastar do canto; penaliza reduzir distância
            corner_bonus = max(0, dist_next - dist_now)   # quanto mais longe, melhor
            corner_penalty = max(0, dist_now - dist_next) # se aproxima, penaliza

        # Penalizar células de baixo grau (0-1 saídas) — especialmente evita encostar duro no canto
        # (mantém >1 via disponível sempre que der)
        low_deg_penalty = 1 if deg <= 1 else 0
        med_deg_penalty = 1 if deg == 2 else 0  # 2 saídas é típico de beco de parede; penaliza levemente

        # Score final:
        #  comer (1/0), área (maior melhor), -dist_food (menor melhor),
        #  +corner_bonus, -corner_penalty, -anti_back, -in_recent, -low_deg_penalty, -med_deg_penalty
        return (
            1 if will_eat else 0,
            area,
            -dist_food,
            corner_bonus,
            -corner_penalty,
            -anti_back,
            -in_recent,
            -(2 * low_deg_penalty),   # peso maior para deg<=1
            -(1 * med_deg_penalty),   # peso menor para deg==2
        )

    if safe_moves:
        scored = [ (score_move(d,nxt,we), d) for (d,nxt,we) in safe_moves ]
        scored.sort(reverse=True, key=lambda x: x[0])
        return scored[0][1]

    # 3) sem movimentos que preservem acesso à cauda: escolhe “menos pior” com heurística
    fallback = [ (score_move(d,nxt,we), d) for (d,nxt,we) in candidates ]
    fallback.sort(reverse=True, key=lambda x: x[0])
    return fallback[0][1]

# ===========================
# Game
# ===========================
class SnakeGame:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((GRID_W * CELL, GRID_H * CELL))
        pygame.display.set_caption("Snake IA (anti-loop & anti-canto)")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 20)

        mid = (GRID_W // 2, GRID_H // 2)
        self.snake = deque([mid, (mid[0]-1, mid[1]), (mid[0]-2, mid[1])])
        self.direction = DIRS["RIGHT"]
        self.food = self.spawn_food()
        self.score = 0
        self.game_over = False
        self.steps = 0
        self.max_steps_without_food = GRID_W * GRID_H * 10
        self.head_hist = deque(maxlen=16)  # histórico maior ajuda detectar canto

    def spawn_food(self):
        empty = {(x, y) for x in range(GRID_W) for y in range(GRID_H)} - set(self.snake)
        return random.choice(list(empty))

    def reset(self):
        mid = (GRID_W // 2, GRID_H // 2)
        self.snake = deque([mid, (mid[0]-1, mid[1]), (mid[0]-2, mid[1])])
        self.direction = DIRS["RIGHT"]
        self.food = self.spawn_food()
        self.score = 0
        self.game_over = False
        self.steps = 0
        self.head_hist.clear()

    def step(self):
        head = self.snake[0]
        if not self.head_hist or self.head_hist[-1] != head:
            self.head_hist.append(head)

        # IA com anti-loop + anti-canto
        self.direction = choose_ai_move(head, self.food, list(self.snake), list(self.head_hist))
        nxt = add(head, self.direction)

        # Checagem final
        body_no_tail = set(list(self.snake)[:-1])
        will_eat = (nxt == self.food)
        if not in_bounds(*nxt):
            self.game_over = True
            return
        if will_eat:
            if nxt in set(self.snake):
                self.game_over = True
                return
        else:
            if nxt in body_no_tail:
                self.game_over = True
                return

        # Move
        self.snake.appendleft(nxt)
        if will_eat:
            self.score += 1
            self.food = self.spawn_food()
            self.steps = 0
        else:
            self.snake.pop()

        self.steps += 1
        if self.steps > self.max_steps_without_food:
            self.game_over = True

    def draw_grid(self):
        for x in range(GRID_W):
            for y in range(GRID_H):
                rx = x * CELL
                ry = y * CELL
                pygame.draw.rect(self.screen, GRID_COLOR, (rx, ry, CELL, CELL), 1)

    def draw(self):
        self.screen.fill(BG_COLOR)
        self.draw_grid()

        fx, fy = self.food
        pygame.draw.rect(
            self.screen, FOOD_COLOR,
            (fx * CELL + MARGIN, fy * CELL + MARGIN, CELL - 2*MARGIN, CELL - 2*MARGIN),
            border_radius=6
        )

        for i, (x, y) in enumerate(self.snake):
            color = HEAD_COLOR if i == 0 else SNAKE_COLOR
            pygame.draw.rect(
                self.screen, color,
                (x * CELL + MARGIN, y * CELL + MARGIN, CELL - 2*MARGIN, CELL - 2*MARGIN),
                border_radius=8 if i == 0 else 6
            )

        txt = self.font.render(f"Score: {self.score}", True, TEXT_COLOR)
        self.screen.blit(txt, (8, 8))

        if self.game_over:
            over = self.font.render("GAME OVER - Pressione R para reiniciar", True, TEXT_COLOR)
            rect = over.get_rect(center=(GRID_W * CELL // 2, GRID_H * CELL // 2))
            self.screen.blit(over, rect)

        pygame.display.flip()

    def run(self):
        running = True
        while running:
            self.clock.tick(SPEED)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and self.game_over:
                    if event.key == pygame.K_r:
                        self.reset()

            if not self.game_over:
                self.step()
            self.draw()

        pygame.quit()

if __name__ == "__main__":
    SnakeGame().run()
