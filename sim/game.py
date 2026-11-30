"""4단계 최소 시뮬레이터: 1초 틱, 0~20분, 10명 모두 규칙 봇.

정글러는 bots.JunglerBot, 라이너는 bots.LanerBot이 결정한다. 이 파일은 결정의 '결과'(이동, 처치 시간,
보상, 사망, 시야)만 계산한다. 결정 시점은 3단계에서 정한 대로 행동이 끝났을 때 + 이동 중 5초마다 + 새 정보.
"""
import random
from types import SimpleNamespace
from dataclasses import dataclass, field

from . import events
from .data import Rules, lerp_level
from .mapgraph import MapGraph
from .vision import detect_prob, team_vision

ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
LANE_OF = {"TOP": "top", "MIDDLE": "mid", "BOTTOM": "bot", "UTILITY": "bot"}
SIDE = {100: "B", 200: "R"}
GAME_END_S = 1200


def _load_mid_table():
    import json as _json
    import os as _os
    p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "mid_matchups.json")
    if not _os.path.exists(p):
        return {}, [], []
    t = _json.load(open(p, encoding="utf-8"))["table"]
    keys = sorted(t)
    return t, keys, [t[k].get("games", 1) for k in keys]


MID_TABLE, MID_KEYS, MID_W = _load_mid_table()


@dataclass
class Champ:
    pid: int
    team: int
    role: str
    node: str
    ms: float = 345.0
    hp: float = 1.0
    xp: float = 0.0
    level: int = 1
    earned: float = 0.0          # 시작 골드 500 제외 누적 획득
    spent: float = 0.0
    item_gold: float = 0.0
    lane_cs: float = 0.0
    monster_gold: float = 0.0    # 정글러: 캠프에서 번 골드(몬스터 사냥꾼 패널티 판정용)
    minion_gold: float = 0.0     # 정글러: 라인 미니언에서 번 골드
    jungle_cs: int = 0
    bounty: float = 0.0          # 현상금 골드(+면 셧다운 쌓임, −면 연속 사망으로 깎임)
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    path: list = field(default_factory=list)
    edge_left: float = 0.0
    task: dict = None
    busy_until: float = 0.0
    dead_until: float = -1.0
    flash_at: float = 0.0        # 이 시각부터 점멸 사용 가능
    exposures: list = field(default_factory=list)   # 적 시야 노출 (시각, 머문 초). 갱 발각은 최근 seen_window_s만 봄
    champion: str = ""
    homeguard_left: float = 0.0  # 우물 이속 효과가 남은 이동 거리
    homeguard_t: float = 0.0     # 우물을 나선 뒤 지난 초
    respawned: bool = False      # 마지막으로 우물에 온 이유가 부활이면 True
    pull_credit: float = 0.0     # 직전 캠프를 다음 캠프 쪽으로 당겨 잡아 줄어드는 이동 시간(초)
    last_decision: float = -99.0
    # 정글러 전용
    smite_charges: int = 0
    smite_next: float = 0.0
    treats: int = 0
    next_bonus_treat: float = 0.0
    clear_mult: float = 1.0
    route: list = field(default_factory=list)
    first_clear_done_s: float = None
    first_recall_s: float = None
    big_kills: int = 0
    # 라이너 전용
    retreat_until: float = 0.0
    ward_charges: int = 0
    ward_next: float = 0.0
    next_trade: float = 0.0
    lane_override: str = None    # 14분 전후 라인 바꾸기(원딜·서폿 미드, 미드 바텀)
    group_until: float = 0       # 탑이 14분 이후 잠깐 다른 라인으로 합류(이 시각까지 lane_override)
    last_group: float = -999.0   # 마지막 무리 교전 시각
    support_wards: float = 0.0   # 서폿 아이템 와드 충전(실수)
    legendaries: int = 0         # 완성 아이템 수(아이템 골드 문턱으로 셈, params items.legendary_item_gold)
    fight_bonus: float = 0.0     # 후반(sim/late.py): 바론·장로 버프·영혼이 주는 교전 로그오즈 보정

    def alive(self, now):
        return now >= self.dead_until

    def flash_ready(self, now):
        return now >= self.flash_at

    @property
    def total_gold(self):
        return 500 + self.earned

    @property
    def unspent(self):
        return 500 + self.earned - self.spent

    @property
    def lane(self):
        return self.lane_override or LANE_OF.get(self.role)


@dataclass
class Camp:
    cid: str
    kind: str        # camps.json 키
    node: str
    side: int
    alive: bool = False
    spawn_at: float = 0.0
    level: int = 1
    first: bool = True


RADIUS_VISION = True


class Game:
    def __init__(self, seed=0, cognition="challenger", rules=None, bot_classes=None, jungler_override=None, horizon=GAME_END_S):
        """jungler_override = {팀: (game, champ) → 봇}. 5단계 학습 정글러를 한 팀에만 넣을 때 쓴다."""
        from .bots import JunglerBot, LanerBot
        self.horizon = horizon
        self.rules = rules or Rules()
        self.p = self.rules.params
        self.map = MapGraph(self.rules.map)
        self.rng = random.Random(seed)
        self.cog = self.p["cognition"]["profiles"][cognition]
        self.recall_model = self.rules.laner_recall
        self.t = 0
        self.frames = []
        self.events = []
        self.wards = []
        self.first_blood = False
        self.wave = {"top": 0.5, "mid": 0.5, "bot": 0.5}   # 블루 기준 웨이브 위치(0 = 블루 포탑)
        # 팀별로 적 정글러를 마지막으로 본 (노드, 인지된 시각)
        self.enemy_jgl_seen = {100: (None, -999.0), 200: (None, -999.0)}
        self.radius_vision = RADIUS_VISION   # False면 예전 '같은 노드만' 시야(비교용)
        self._vis_cache = {}
        # 팀별로 적 챔피언을 마지막으로 본 상태(맵핵 금지 규칙, 공정 비교 설계 2장). pid → {t, node, hp, item_gold, flash_ready_at}
        # 관측·봇 판단은 보이지 않는 적의 실제 체력·아이템·점멸 대신 이 값을 쓴다. 사망은 전체 알림이라 부활 후 체력 1로 갱신
        self.intel = {100: {}, 200: {}}
        # 팀별 '새 정보' 카운터(적 정글러 발견, 킬, 오브젝트 생성). 3단계 결정 주기의 세 번째 조건
        self.info_version = {100: 0, 200: 0}
        # 정글러가 라인 미니언을 먹는 동안 그 라인 라이너는 수입이 없다(같은 웨이브를 나눠 먹지 않음)
        self.lane_taken_until = {"top": -1.0, "mid": -1.0, "bot": -1.0}

        self.champs = []
        for team in (100, 200):
            for i, role in enumerate(ROLES):
                c = Champ(pid=i + 1 + (0 if team == 100 else 5), team=team, role=role, node=f"{SIDE[team]}_fountain")
                self.champs.append(c)
        self.mid_matchup = None
        mm = self.p["lanes"].get("mid_matchup") or {}
        if mm.get("enabled") and MID_TABLE:
            key = self.rng.choices(MID_KEYS, weights=MID_W)[0]
            a, b = key.split("|")
            if self.rng.random() < 0.5:
                a, b = b, a
            mids = {c.team: c for c in self.champs if c.role == "MIDDLE"}
            mids[100].champion, mids[200].champion = a, b
            # 블루 기준 10분 골드 차(표는 사전순 A 기준)
            gd = MID_TABLE[key]["gold_diff"] * (1 if key.split("|")[0] == a else -1)
            self.mid_matchup = {"blue_gold_edge": gd * mm["scale"], "until_s": mm["until_s"]}
        jb, lb = (bot_classes or (JunglerBot, LanerBot))
        override = jungler_override or {}
        self.bots = {c.pid: ((override.get(c.team) or jb)(self, c) if c.role == "JUNGLE" else lb(self, c)) for c in self.champs}

        self.camps = {}
        for team in (100, 200):
            for kind in ("blue", "red", "gromp", "wolves", "raptors", "krugs"):
                node = f"{SIDE[team]}_{kind}"
                self.camps[node] = Camp(node, kind, node, team, spawn_at=self.rules.camps[kind]["first_spawn_s"])
        for node in ("river_top_scuttle", "river_bot_scuttle"):
            self.camps[node] = Camp(node, "scuttle", node, 0, spawn_at=self.rules.camps["scuttle"]["first_spawn_s"])

        o = self.rules.objectives
        self.objectives = {
            "dragon": {"node": "dragon_pit", "alive": False, "spawn_at": o["drake"]["first_spawn_s"], "respawn": o["drake"]["respawn_s"], "until": None},
            "grubs": {"node": "baron_pit", "alive": False, "spawn_at": o["voidgrubs"]["spawn_s"], "respawn": None, "until": o["voidgrubs"]["despawn_s"]},
            "herald": {"node": "baron_pit", "alive": False, "spawn_at": o["rift_herald"]["spawn_s"], "respawn": None, "until": o["rift_herald"]["despawn_s"]},
        }
        from .lanes import Lanes
        self.lanes = Lanes(self)
        self.gank_alert = {}   # (지키는 팀, 라인) → 마지막 갱 시각
        self.obj_taken = {"dragon": {100: 0, 200: 0}, "grubs": {100: 0, 200: 0}, "herald": {100: 0, 200: 0}}
        self.grub_stacks = {100: 0, 200: 0}   # 시뮬은 유충 3마리를 한 번에 잡는다
        self.herald_at = None                  # (처치 시각, 팀)
        # 후반 확장(sim/late.py): horizon이 20분보다 길 때만. ended = 이긴 팀(넥서스·항복), None이면 진행 중
        self.ended = None
        self.late = None
        if horizon > GAME_END_S:
            from .late import Late
            self.late = Late(self)

    # ------------------------------------------------------------------ 조회
    def ally(self, c, role):
        return next(x for x in self.champs if x.team == c.team and x.role == role)

    def enemy(self, c, role):
        return next(x for x in self.champs if x.team != c.team and x.role == role)

    def avg_level(self):
        return sum(c.level for c in self.champs) / len(self.champs)

    def lane_node(self, lane):
        return f"{lane}_center"

    def tower_node(self, lane, team):
        return f"{lane}_{SIDE[team]}_outer"

    def xy(self, c):
        """챔피언의 지금 좌표(엣지 위면 보간). 죽어 있으면 None."""
        if not c.alive(self.t):
            return None
        n = self.map.nodes
        a = n[c.node]
        if not c.path:
            return a["x"], a["y"]
        b = n[c.path[0]]
        d = self.map.dist(c.node, c.path[0]) or 1.0
        frac = min(1.0, max(0.0, 1 - c.edge_left / d))
        return a["x"] + (b["x"] - a["x"]) * frac, a["y"] + (b["y"] - a["y"]) * frac

    def wave_for(self, team, lane):
        w = self.wave[lane]
        return w if team == 100 else 1 - w

    def vision(self, team):
        # 한 틱 안에서는 같은 시야를 쓴다(1초 단위 근사, 반응 지연 0.4초보다 짧지 않음). 와드 설치·사망 때 비움
        key = (team, self.t, len(self.wards))
        hit = self._vis_cache.get(key)
        if hit is not None:
            return hit
        vr = self.rules.vision if self.radius_vision else None
        v = team_vision(team, self.champs, self.wards, self.map.nodes, self.t, pos=self.xy, rules=vr)
        if len(self._vis_cache) > 8:
            self._vis_cache.clear()
        self._vis_cache[key] = v
        return v

    def trinket(self):
        """장신구 와드 (지속 초, 재충전 초): 평균 챔피언 레벨로 [1, 18] 값 보간(rules/vision.json stealth_ward)."""
        sw = self.rules.vision["stealth_ward"]["value"]
        f = (sum(c.level for c in self.champs) / max(1, len(self.champs)) - 1) / 17 if self.champs else 0.0
        lerp = lambda ab: ab[0] + (ab[1] - ab[0]) * f
        return lerp(sw["duration_s"]), lerp(sw["recharge_s"])

    def place_ward(self, c, node, duration=None):
        """와드 설치. 장신구 와드는 한 명당 맵에 max_on_map_per_player개까지(넘으면 가장 오래된 것이 사라짐)."""
        cap = self.rules.vision["stealth_ward"]["value"]["max_on_map_per_player"]
        mine = [w for w in self.wards if w.get("pid") == c.pid and w["until"] > self.t and w.get("kind") != "support"]
        if len(mine) >= cap:
            self.wards.remove(min(mine, key=lambda w: w["until"]))
        self.wards.append({"team": c.team, "node": node, "until": self.t + (duration or self.trinket()[0]), "pid": c.pid})

    # ------------------------------------------------------------------ 보상
    def give_xp(self, c, xp):
        c.xp += xp
        c.level = self.rules.level_for_xp(c.xp)

    def give_gold(self, c, g, gv=False):
        """gv=True: 미니언·몬스터 수입(현상금 누적 비율이 다름, rules/combat.json bounty)."""
        c.earned += g
        if gv and g > 0:
            b = self.rules.combat["bounty"]
            if c.bounty < 0:
                c.bounty = min(0.0, c.bounty + g / b["gv_gold_per_bounty_negative"])
            else:
                c.bounty += g / b["gv_gold_per_bounty"]

    def kill_value(self, victim):
        """처치 골드 = 레벨별 기본 + 현상금(셧다운은 기본+100 이상일 때만), 최소값 아래로는 안 내려감."""
        b = self.rules.combat["bounty"]
        base = b["base_by_level"][victim.level - 1]
        extra = victim.bounty if victim.bounty < 0 or victim.bounty >= b["shutdown_min"] else 0.0
        return max(b["min"], base + extra)

    def kill(self, killer, victim, assists):
        cb = self.rules.combat
        # 근처에 있던 킬러 팀원도 어시스트(실제 어시스트는 10초 안 피해·보조). 교전 결과 식은 살아남은 교전 참가자만 넣음
        pa = self.p["skirmish"]["assist_near"]
        vn, have = self.map.nodes[victim.node], {killer.pid} | {a.pid for a in assists}
        assists = list(assists) + [m for m in self.champs if m.team == killer.team and m.pid not in have and m.alive(self.t)
                                   and (self.map.nodes[m.node]["x"] - vn["x"]) ** 2 + (self.map.nodes[m.node]["y"] - vn["y"]) ** 2
                                   <= pa["radius"] ** 2 and self.rng.random() < pa["prob"]]
        b = cb["bounty"]
        value = self.kill_value(victim)
        gold = value + (cb["first_blood_bonus"] if not self.first_blood else 0)
        self.first_blood = True
        self.give_gold(killer, gold)
        killer.bounty += value / b["kill_gold_per_bounty"]
        killer.kills += 1
        kxp = cb["kill_xp"]["base"] + cb["kill_xp"]["per_victim_level"] * (victim.level - 1)
        self.give_xp(killer, kxp)
        for a in assists:
            a.assists += 1
            share = value * b["assist_share"] / len(assists)
            self.give_gold(a, share)
            a.bounty += share / b["kill_gold_per_bounty"]
            self.give_xp(a, kxp * 0.5 / len(assists))
        victim.deaths += 1
        dist = value * (1 + (b["assist_share"] if assists else 0))
        victim.bounty = 0.0 if victim.bounty > 0 else victim.bounty - dist / b["death_gold_per_bounty"]
        died_at = victim.node
        victim.dead_until = self.t + cb["death_timer_s"][victim.level - 1] * (self.late.death_mult() if self.late else 1.0)
        victim.path, victim.task, victim.hp = [], None, 1.0
        self._vis_cache.clear()
        rec = self.intel[300 - victim.team].setdefault(victim.pid, {"flash_ready_at": 0.0})
        rec.update(t=self.t, node=f"{SIDE[victim.team]}_fountain", hp=1.0)   # 사망은 전체 알림, 부활하면 체력 가득
        victim.node = f"{SIDE[victim.team]}_fountain"
        victim.exposures = []
        victim.respawned = True
        self.shop(victim)   # 죽어 있는 동안 상점 이용
        self.bump_info()
        self.events.append({"t": self.t, "type": "kill", "killer": killer.pid, "victim": victim.pid, "assists": [a.pid for a in assists],
                            "node": died_at})

    # ------------------------------------------------------------------ 아는 정보(맵핵 금지)
    def update_intel(self):
        for team in (100, 200):
            vis = self.vision(team)
            known = self.intel[team]
            for e in self.champs:
                if e.team == team or not e.alive(self.t) or e.node not in vis:
                    continue
                rec = known.setdefault(e.pid, {"flash_ready_at": 0.0})
                rec.update(t=self.t, node=e.node, hp=e.hp, item_gold=e.item_gold)

    def note_flash(self, c):
        """c가 점멸을 썼다. 그 자리를 보던 적 팀만 쿨을 안다(보이지 않으면 '있다고 가정'이 그대로)."""
        team = 300 - c.team
        if c.node in self.vision(team):
            self.intel[team].setdefault(c.pid, {"flash_ready_at": 0.0})["flash_ready_at"] = c.flash_at

    def known_hp(self, team, e):
        if not e.alive(self.t):
            return 0.0
        return self.intel[team].get(e.pid, {}).get("hp", 1.0)

    def known_flash_ready(self, team, e):
        return self.t >= self.intel[team].get(e.pid, {}).get("flash_ready_at", 0.0)

    def known_item_gold(self, team, e):
        return self.intel[team].get(e.pid, {}).get("item_gold", 0.0)

    def bump_info(self, team=None):
        for tm in ((team,) if team else (100, 200)):
            self.info_version[tm] += 1

    # ------------------------------------------------------------------ 이동
    def move_to(self, c, dest):
        if c.path and c.edge_left > 0:
            self._reroute(c, dest)
            return
        c.path = self.map.path(c.node, dest)
        c.edge_left = self.map.dist(c.node, c.path[0]) if c.path else 0.0
        if c.pull_credit and c.path and self.map.nodes[c.node]["kind"] in ("camp", "scuttle"):
            c.edge_left -= c.pull_credit * c.ms     # 직전 캠프를 이쪽으로 당기며 잡았으니 그만큼 이미 와 있음
        c.pull_credit = 0.0
        if self.map.nodes[c.node]["kind"] == "fountain" and c.path and self.t >= 20:   # 0:20부터 받음
            self._start_homeguard(c)

    def _reroute(self, c, dest):
        """엣지 중간에서 목적지를 바꿀 때 지금까지 간 거리를 버리지 않는다(5단계: 이동 중 5초마다 다시 고름).

        c.node와 c.path[0] 사이에 있으므로, 앞 노드로 계속 가는 길과 뒤 노드로 돌아가는 길 중 짧은 쪽을 고른다.
        """
        ahead = c.path[0]
        traveled = max(0.0, self.map.dist(c.node, ahead) - c.edge_left)
        via_ahead = c.edge_left + self.map.dist(ahead, dest)
        via_back = traveled + self.map.dist(c.node, dest)
        if via_ahead <= via_back:
            c.path = [ahead] + self.map.path(ahead, dest)
        else:
            c.path = [c.node] + self.map.path(c.node, dest)
            c.edge_left = traveled
        c.pull_credit = 0.0

    def _start_homeguard(self, c):
        """우물 이속 효과(wiki:Homeguard, V26.01). 정글에 들어가면 사라지고, 라인에서는 외곽 포탑 500 뒤까지 유지."""
        hg = self.rules.combat["homeguard"]
        if c.role == "JUNGLE":
            c.homeguard_left = self.map.dist(c.node, c.path[0])   # 정글에 들어가면 사라지므로 우물에서 나가는 첫 엣지까지
        else:
            c.homeguard_left = max(0.0, self.map.dist(c.node, self.tower_node(c.lane, c.team)) - 500)
        c.homeguard_t = 0.0

    def homeguard_bonus(self, c):
        hg = self.rules.combat["homeguard"]
        if c.respawned and self.t < 840:
            return hg["respawn_before_14"]
        start, end = hg["spawn_before_14"] if self.t < 840 else hg["spawn_after_14"]
        return max(end, start - (start - end) * c.homeguard_t / hg["decay_s"])

    def _advance(self, c):
        if not c.path or self.t < c.busy_until:
            return
        step = c.ms
        if c.homeguard_left > 0:
            step = c.ms * (1 + self.homeguard_bonus(c))
            c.homeguard_left -= step
            c.homeguard_t += 1
        c.edge_left -= step
        while c.path and c.edge_left <= 0:
            c.node = c.path.pop(0)
            self._on_node(c)
            if c.path:
                c.edge_left += self.map.dist(c.node, c.path[0])

    def pos(self, c):
        """지금 좌표: 노드 사이를 걷는 중이면 간 만큼 보간(분 프레임 위치 비교용)."""
        a = self.map.nodes[c.node]
        if not c.path:
            return a["x"], a["y"]
        b = self.map.nodes[c.path[0]]
        d = self.map.dist(c.node, c.path[0]) or 1.0
        f = min(1.0, max(0.0, 1 - c.edge_left / d))
        return round(a["x"] + f * (b["x"] - a["x"])), round(a["y"] + f * (b["y"] - a["y"]))

    def _on_node(self, c):
        """노드에 닿을 때 적 시야 노출을 기록하고, 적이 알아채면 그 팀의 '마지막으로 본 정글러'를 갱신한다."""
        enemy_team = 300 - c.team
        self._vis_cache.clear()   # 누군가 노드에 닿았으니 시야를 다시 계산
        if c.node not in self.vision(enemy_team):
            return
        dwell = self.p["cognition"]["node_dwell_radius"] / c.ms
        if c.path:   # 목적지는 노출로 치지 않는다(도착하면 어차피 보임)
            c.exposures.append((self.t, dwell))
            c.exposures = c.exposures[-8:]
        if c.role == "JUNGLE" and self.rng.random() < detect_prob([dwell], self.cog):
            self.enemy_jgl_seen[enemy_team] = (c.node, self.t + self.cog["reaction_s"])
            self.bump_info(enemy_team)

    # ------------------------------------------------------------------ 정글
    def jungler_dps(self, c, epic=False):
        pj = self.p["jungler"]
        dps = pj["dps_level1"] * c.clear_mult * (1 + pj["dps_per_level"] * (c.level - 1)) \
            * (1 + pj["dps_per_1000_item_gold"] * c.item_gold / 1000)
        if epic:
            return dps * self.p["objective"]["epic_dps_factor"]
        pet = 20 + (150 - 20) * (c.level - 1) / 17          # positions.json pet_damage 기본 20~150
        bonus = self.rules.positions["jungle_item"]["monster_damage"]["bonus_damage_to_non_epic"]
        return dps * (1 + bonus) + pet

    def smite_damage(self, c):
        dmg = self.rules.positions["smite"]["damage_true"]
        th = self.rules.positions["smite"]["upgrade_thresholds_treats"]
        if c.treats >= th["primal"]:
            return dmg["primal"]
        if c.treats >= th["unleashed"]:
            return dmg["unleashed"]
        return dmg["smite"]

    def _formula_clear_time(self, c, kind, lv, use_smite, first=False):
        """체력 ÷ 초당 피해 모델. 절대값이 아니라 실측 기준 시간과의 비율로만 쓴다."""
        spec = self.rules.camps[kind]
        aoe = self.p["jungler"]["aoe_small_unit_factor"]
        large = small = 0.0
        for u in spec["units"]:
            hp_rng = u.get("hp_first_spawn") if (kind == "scuttle" and first) else u["hp"]
            hp = lerp_level(hp_rng, lv) * u.get("count", 1)
            if u.get("large"):
                large += hp
            else:
                small += hp
        if use_smite:
            large = max(large * 0.1, large - self.smite_damage(c))
        return 2.0 + (large + aoe * small) / self.jungler_dps(c)

    def _ref_ratio(self, kind):
        """실측 처치 시간 ÷ 같은 조건의 공식 시간. 실측이 없는 캠프(바위게)는 실측 캠프들의 평균."""
        cache = self.__dict__.setdefault("_ref_cache", {})
        if kind not in cache:
            ref = self.p["jungler"]["reference_clear"]
            def ratio(k):
                r = ref["camps"][k]
                me = SimpleNamespace(level=r["level"], clear_mult=1.0, item_gold=0.0, treats=0)
                return r["seconds"] / self._formula_clear_time(me, k, 1, r["smite"])
            if kind in ref["camps"]:
                cache[kind] = ratio(kind)
            else:
                cache[kind] = sum(ratio(k) for k in ref["camps"]) / len(ref["camps"])
        return cache[kind]

    def camp_clear_time(self, c, camp, use_smite):
        """kk 실측(마스터 이, 연습 모드) 처치 시간을 기준으로, 레벨·아이템·챔피언 차이·몬스터 레벨은 공식 비율로 반영."""
        t = self._formula_clear_time(c, camp.kind, camp.level, use_smite, camp.first)
        return t * self._ref_ratio(camp.kind)

    def camp_rewards(self, c, camp):
        spec = self.rules.camps[camp.kind]
        lv = camp.level
        gold = spec.get("camp_gold")
        if gold is None:
            gold = sum(lerp_level(u["gold"], lv) * u.get("count", 1) for u in spec["units"])
        xp = sum(lerp_level(u["xp"], lv) * u.get("count", 1) for u in spec["units"])
        n_large = sum(1 for u in spec["units"] if u.get("large"))
        bx = self.rules.positions["jungle_item"]["large_monster_bonus_xp"]
        xp += bx["per_kill"] * n_large
        if c.big_kills == 0:
            xp += bx["first_kill_extra"]
        if c.treats >= self.rules.positions["role_quests"]["jungle"]["required_points"]:
            gold += 10
            xp += 10
        c.big_kills += n_large
        c.treats += n_large
        return gold, xp

    def start_camp(self, c, camp):
        use = self.bots[c.pid].use_smite(camp)
        if use:
            c.smite_charges -= 1
            if c.smite_charges == 1 and c.smite_next <= self.t:
                c.smite_next = self.t + self.rules.positions["smite"]["recharge_s"]
        dur = self.camp_clear_time(c, camp, use)
        c.busy_until = self.t + dur
        c.task = {"kind": "clearing", "camp": camp.cid, "until": c.busy_until, "dur": dur}

    def finish_camp(self, c, camp):
        pj = self.p["jungler"]
        if camp.alive:
            gold, xp = self.camp_rewards(c, camp)
            c.monster_gold += gold
            self.give_gold(c, gold, gv=True)
            self.give_xp(c, xp)
            c.jungle_cs += 4
            camp.alive, camp.first = False, False
            respawn = self.rules.camps[camp.kind]["respawn_s"]
            camp.spawn_at = self.t + respawn
            c.hp = min(1.0, c.hp - pj["hp_loss_per_clear_s"] * c.task["dur"] + pj["kill_heal"])
            c.pull_credit = pj["pull_overlap_s"]
            self.events.append({"t": self.t, "type": "camp", "pid": c.pid, "camp": camp.cid})
        c.task = None

    # ------------------------------------------------------------------ 오브젝트
    def objective_time(self, c, name, helpers):
        lv = max(self.avg_level(), {"dragon": 6, "grubs": 7, "herald": 9, "baron": 11, "elder": 13}[name])
        o = self.rules.objectives
        if name in ("baron", "elder"):
            hp = self.late.epic_hp(name, lv)
        elif name == "dragon":
            hp = 3625 + 375 * (lv - 1)
        elif name == "grubs":
            hp = lerp_level(o["voidgrubs"]["stats_v26_1"]["hp_by_level"], lv) * 3
        else:
            hp = lerp_level(o["rift_herald"]["stats_v26_1"]["hp_by_level"], lv)
        dps = self.jungler_dps(c, epic=True) + len(helpers) * self.p["objective"]["helper_dps"]
        return hp / dps * self.p["objective"].get("time_mult", {}).get(name, 1.0)

    def contest_objective(self, c, rival):
        """같은 오브젝트 앞 두 정글러: 레벨 차로 승자를 뽑고 진 쪽은 일정 확률로 사망, 작업을 접는다. c가 이기면 True."""
        p_win = 0.5 + 0.1 * (c.level - rival.level)
        win, lose = (c, rival) if self.rng.random() < p_win else (rival, c)
        if self.rng.random() < self.p["objective"]["contest_loser_death"]:
            self.kill(win, lose, [])
        lose.task = None
        lose.busy_until = self.t
        return win is c

    def _steal_prob(self, team):
        """막으러 온 적 정글러가 둥지에 있을 때 바론·장로를 뺏길 확률. 치는 팀의 골드 상태별(앞섬/비슷/뒤짐).
        실제 6,000판 분 프레임 근사로 맞춤(sim/baron_minute.py): 뒤진 팀 시도의 16%가 뺏김."""
        sp = self.p["late"]["steal_prob"]
        if not isinstance(sp, (list, tuple)):
            return sp
        return sp[("ahead", "even", "behind").index(self.late.state(team))]

    def finish_objective(self, c, name, helpers):
        ob = self.objectives[name]
        if not ob["alive"]:
            c.task = None
            return
        rival = self.enemy(c, "JUNGLE")
        if rival.task and rival.task.get("kind") == "objective" and rival.task.get("name") == name and rival.alive(self.t) and rival.node == ob["node"]:
            # 둘 다 오브젝트 앞: 레벨 차로 승자를 뽑고 진 쪽은 일정 확률로 사망
            p_win = 0.5 + 0.1 * (c.level - rival.level)
            if self.rng.random() > p_win:
                c, rival, helpers = rival, c, rival.task.get("helpers", [])
            if self.rng.random() < self.p["objective"]["contest_loser_death"]:
                self.kill(c, rival, [])
            rival.task = None
        elif name in ("baron", "elder") and self.late is not None and rival.alive(self.t) and rival.node == ob["node"] \
                and self.rng.random() < self._steal_prob(c.team):
            # 막으러 온 적 정글러의 강타 스틸(리플레이 64판, sim/baron_attempts.py로 맞춤)
            c, helpers = rival, []
            self.events.append({"t": self.t, "type": "steal", "name": name, "team": c.team})
        o = self.rules.objectives
        lv = self.avg_level()
        group = [c] + [h for h in helpers if h.alive(self.t)]
        # 에픽 몬스터가 때리는 피해: 함께 친 인원이 나눠 받는다(params objective.hp_loss_per_kill, 실제 받은 피해 회귀)
        c.hp = max(0.05, c.hp - self.p["objective"]["hp_loss_per_kill"].get(name, 0.3) / len(group))
        if name == "dragon":
            for m in group:
                self.give_gold(m, o["drake"]["rewards"]["kill_gold"])
                self.give_xp(m, lerp_level(o["drake"]["rewards"]["local_xp"], lv))
        elif name in ("baron", "elder"):
            pass   # 보상·버프는 sim/late.py on_kill
        elif name == "grubs":
            r = o["voidgrubs"]["rewards_each"]
            for m in group:
                self.give_gold(m, r["local_gold"] * 3)
                self.give_xp(m, r["xp"] * 3)
        else:
            r = o["rift_herald"]["rewards"]
            self.give_gold(c, r["gold_to_killer"])
            for m in group:
                self.give_xp(m, r["xp"])
        self.obj_taken[name][c.team] += 1
        if name == "grubs":
            self.grub_stacks[c.team] += 3
        elif name == "herald":
            self.herald_at = (self.t, c.team)
        ob["alive"] = False
        ob["spawn_at"] = self.t + ob["respawn"] if ob["respawn"] else None
        if self.late:
            self.late.on_kill(c, name, group)
        self.events.append({"t": self.t, "type": "objective", "name": name, "team": c.team, "pid": c.pid, "people": len(group)})
        c.task = None

    # ------------------------------------------------------------------ 귀환
    def start_recall(self, c):
        c.path = []
        c.busy_until = self.t + self.rules.combat["recall_channel_s"]
        c.task = {"kind": "recalling"}

    def shop(self, c):
        """남은 골드를 모두 아이템으로. 첫 300골드 넘는 구매에 신발(정글러 이속)을 넣는다."""
        buy = c.unspent
        self.events.append({"t": self.t, "type": "shop", "pid": c.pid, "gold": round(buy)})
        if c.item_gold < 300 <= c.item_gold + buy and c.role == "JUNGLE":
            c.ms += self.p["jungler"]["boots_ms"]
        c.item_gold += buy
        c.spent += buy
        li = self.p.get("items", {}).get("legendary_item_gold", {}).get(c.role)
        if li:
            first, step = li
            c.legendaries = 0 if c.item_gold < first else 1 + int((c.item_gold - first) // step)

    def finish_recall(self, c):
        c.node = f"{SIDE[c.team]}_fountain"
        c.respawned = False
        c.hp = 1.0
        self.shop(c)
        if c.role == "JUNGLE" and c.first_recall_s is None:
            c.first_recall_s = self.t
        self.events.append({"t": self.t, "type": "recall", "pid": c.pid})
        c.task = None

    # ------------------------------------------------------------------ 틱
    def _spawns(self):
        for camp in self.camps.values():
            if not camp.alive and self.t >= camp.spawn_at:
                camp.alive, camp.level = True, max(1, round(self.avg_level()))
        for ob in self.objectives.values():
            if ob["until"] is not None and self.t >= ob["until"]:
                ob["alive"] = False
                continue
            if not ob["alive"] and ob["spawn_at"] is not None and self.t >= ob["spawn_at"]:
                ob["alive"], ob["spawn_at"] = True, None
                self.bump_info()
        self.wards = [w for w in self.wards if w["until"] > self.t]

    def _economy(self, c):
        if self.t >= self.rules.passive_start_s:
            self.give_gold(c, self.rules.combat["passive_gold_per_s"])
        if c.role == "JUNGLE":
            pj = self.p["jungler"]
            if self.t >= c.next_bonus_treat:
                c.treats += 1
                self.give_gold(c, self.rules.positions["jungle_item"]["treats"]["bonus_treat_gold"])
                done = c.treats >= self.rules.positions["role_quests"]["jungle"]["required_points"]
                tr = self.rules.positions["jungle_item"]["treats"]
                c.next_bonus_treat = self.t + (tr["bonus_treat_every_s_after_final"] if done else tr["bonus_treat_every_s"])
            if c.smite_charges < 2 and self.t >= c.smite_next:
                c.smite_charges += 1
                c.smite_next = self.t + self.rules.positions["smite"]["recharge_s"]
            if not c.task or c.task.get("kind") not in ("clearing", "objective"):
                c.hp = min(1.0, c.hp + pj["hp_regen_per_s"])

    def _finish_tasks(self, c):
        if not c.task or self.t < c.busy_until:
            return
        kind = c.task["kind"]
        if kind == "clearing":
            self.finish_camp(c, self.camps[c.task["camp"]])
        elif kind == "recalling":
            self.finish_recall(c)
        elif kind == "objective" and c.task.get("started"):
            self.finish_objective(c, c.task["name"], c.task.get("helpers", []))
        elif kind == "ganking" and c.task.get("resolved"):
            c.task = None

    def _skirmish(self):
        """정글·강가 조우 교전: 두 정글러가 가까이 있으면 확률적으로 교전이 난다(3단계 '적 정글러 조우 시 교전 모듈')."""
        ps = self.p["skirmish"]
        j1, j2 = (next(c for c in self.champs if c.team == t and c.role == "JUNGLE") for t in (100, 200))
        if not (j1.alive(self.t) and j2.alive(self.t)) or self.t - getattr(self, "_last_skirmish", -999) < ps["cooldown_s"]:
            return
        if any(self.map.nodes[j.node]["kind"] == "fountain" or (j.task and j.task.get("kind") == "recalling") for j in (j1, j2)):
            return
        n1, n2 = self.map.nodes[j1.node], self.map.nodes[j2.node]
        if ((n1["x"] - n2["x"]) ** 2 + (n1["y"] - n2["y"]) ** 2) ** 0.5 > ps["encounter_range"]:
            return
        if self.rng.random() >= ps["engage_prob_per_s"]:
            return
        self._last_skirmish = self.t
        sides = {}
        for j in (j1, j2):
            side = [j]
            for c in self.champs:
                if c.team == j.team and c.role != "JUNGLE" and c.alive(self.t) and not c.task \
                        and self.map.travel_s(c.node, j.node, c.ms) <= ps["join_travel_s"] and self.rng.random() < ps["join_prob"]:
                    side.append(c)
            sides[j.team] = side
        res = events.resolve_skirmish(sides, self.t, self.rng, ps)
        for pid, hp in res.hp_after.items():
            next(x for x in self.champs if x.pid == pid).hp = hp
        for m in sides[100] + sides[200]:
            m.busy_until = max(m.busy_until, self.t) + res.duration_s
            if m.task and m.task.get("kind") == "clearing":
                m.task["until"] = m.busy_until
        for victim, killer, assists in res.deaths:
            self.kill(killer, victim, assists)
        self._pit_fight(sides[100] + sides[200], res.winner)
        self.events.append({"t": self.t, "type": "skirmish", "node": j1.node, "winner": res.winner,
                            "sizes": [len(sides[100]), len(sides[200])], "deaths": len(res.deaths)})

    def _pit_fight(self, fighters, winner):
        """오브젝트를 치던 중 그 둥지에서 난 교전: 진 팀 정글러는 오브젝트를 놓치고, 이긴 팀 정글러가 살아서 교전에 있었으면 가져간다.
        (2026-11-29 전에는 교전에서 져도 정글러가 살아 있으면 그대로 처치했음. 실제 1,000판은 팀 골드가 앞서야 용을 침: sim/dragon_timing.py)"""
        if not self.p["objective"].get("fight_decides", False):
            return
        for c in self.champs:
            if c.role != "JUNGLE" or c.team == winner or not c.task or c.task.get("kind") != "objective" or not c.task.get("started"):
                continue
            name = c.task["name"]
            ob = self.objectives[name]
            if not ob["alive"] or not any(f.node == ob["node"] for f in fighters):
                continue
            c.task = None
            c.busy_until = self.t
            wj = next((j for j in fighters if j.team == winner and j.role == "JUNGLE" and j.alive(self.t)), None)
            if wj is not None:
                self.events.append({"t": self.t, "type": "objective_flip", "name": name, "team": winner})
                self.finish_objective(wj, name, [f for f in fighters if f.team == winner and f is not wj and f.alive(self.t)])

    def _group_fight(self):
        """여러 명이 모인 교전: 양 팀 합쳐 min_size명 이상이 radius 안(노드 좌표)에 모이면 초당 rate로 교전.
        리플레이 70판 10~20분 킬 판당 24번(3명 이상 관여 11번)인데 정글러·라인 교전만으로는 14번(1.7번)이었다."""
        pg = self.p["group_fight"]
        rate = pg["rate_per_s"][0 if self.t < 840 else 1]
        if self.t < pg["after_s"]:
            return
        nodes = self.map.nodes
        ok = [c for c in self.champs if c.alive(self.t) and nodes[c.node]["kind"] != "fountain"
              and not (c.task and c.task.get("kind") == "recalling") and self.t - c.last_group >= pg["cooldown_s"]]
        self.rng.shuffle(ok)
        used = set()
        for seed in ok:
            if seed.pid in used:
                continue
            n0 = nodes[seed.node]
            near = [c for c in ok if c.pid not in used
                    and (nodes[c.node]["x"] - n0["x"]) ** 2 + (nodes[c.node]["y"] - n0["y"]) ** 2 <= pg["radius"] ** 2]
            sides = {T: [c for c in near if c.team == T] for T in (100, 200)}
            if not sides[100] or not sides[200] or len(near) < pg["min_size"]:
                continue
            used.update(c.pid for c in near)
            if self.rng.random() >= rate * (len(near) - pg["min_size"] + 1):
                continue
            # 근처(join_travel_s 안)에서 달려오는 팀원도 낀다(한타는 여럿이 합류하며 커짐)
            for c in ok:
                if c.pid not in used and self.map.travel_s(c.node, seed.node, c.ms) <= pg["join_travel_s"] \
                        and self.rng.random() < pg["join_prob"]:
                    sides[c.team].append(c)
                    near.append(c)
                    used.add(c.pid)
            res = events.resolve_group(sides, self.t, self.rng, {**self.p["skirmish"], **pg["resolve"]})
            for pid, hp in res.hp_after.items():
                next(x for x in self.champs if x.pid == pid).hp = hp
            for m in near:
                m.last_group = self.t
                m.busy_until = max(m.busy_until, self.t) + res.duration_s
                if m.task and m.task.get("kind") == "clearing":
                    m.task["until"] = m.busy_until
            for victim, killer, assists in res.deaths:
                self.kill(killer, victim, assists)
            self._pit_fight(near, res.winner)
            self.events.append({"t": self.t, "type": "group_fight", "node": seed.node, "winner": res.winner,
                                "sizes": [len(sides[100]), len(sides[200])], "deaths": len(res.deaths)})

    def record_frame(self):
        self.frames.append({
            "t": self.t,
            "p": {c.pid: {"role": c.role, "team": c.team, "gold": round(c.total_gold), "jungle_cs": c.jungle_cs,
                          "lane_cs": int(c.lane_cs), "level": c.level, "xp": round(c.xp),
                          "kills": c.kills, "deaths": c.deaths, "assists": c.assists,
                          "hp": round(c.hp, 3), "node": c.node, "xy": self.pos(c), "alive": c.alive(self.t)} for c in self.champs},
        })

    def step(self):
        self.t += 1
        self._spawns()
        for c in self.champs:
            if not c.alive(self.t):
                continue
            self._economy(c)
            self._finish_tasks(c)
            self._advance(c)
        self._vis_cache.clear()
        self._skirmish()
        self._group_fight()
        self.lanes.tick()
        if self.late:
            self.late.tick()
        self.update_intel()
        for c in self.champs:
            if c.alive(self.t):
                self.bots[c.pid].tick()
        if self.t % 60 == 0:
            self.record_frame()

    def run(self, until=None):
        until = self.horizon if until is None else until
        self.record_frame()
        while self.t < until and self.ended is None:
            self.step()
        return self
