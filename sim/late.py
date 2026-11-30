"""후반 확장(20~35분): 바론·영혼·장로·억제기·넥서스·항복·후반 무리 짓기.

Game(horizon=2100)일 때만 켜진다(기본 1200이면 예전 0~20분 시뮬과 같음). 규칙은 rules/objectives.json(1,000판 대조),
맞춤 값은 sim/params.json late(level calibrated/unverified), 항복은 sim/surrender.json(tools/surrender_fit.py).

- 바론: 20:00 생성·6분 리젠. 처치 팀에 180초 버프 → 교전 보정(fight_bonus), 라인 밀기·공성 배율. 버프 중 라이너는 한 라인으로 모임.
- 영혼: 한 팀이 원소 용 4개 → 영혼(교전 보정), 원소 용은 더 안 나오고 6분 뒤 장로.
- 장로: 6분 리젠, 150초 버프(처형 → 교전 보정 큼).
- 억제기: 라인 4번째 구조물(lanes.TIERS), 깨지면 5분 뒤 다시 생김, 깨진 동안 그 라인 웨이브가 상대 쪽으로 밀림(슈퍼 미니언).
- 넥서스: 억제기가 깨진 라인에서 넥서스 포탑(2개를 한 구조물로) → 넥서스. 넥서스가 깨지면 경기 끝.
- 항복: 15분부터 매 분 골드가 뒤진 팀이 sim/surrender.json 확률로 항복.
- 후반 라이너(kk 확정 기본값 2026-11-29): 20분 뒤 앞선 팀은 탑 사이드 + 나머지 미드, 비슷하면 다 미드, 뒤진 팀은 자기 라인 수비.
"""
import math

from .data import load_json, lerp_level

LATE_END_S = 2100


class Late:
    def __init__(self, game):
        self.g = game
        self.p = game.p["late"]
        o = game.rules.objectives
        game.objectives["baron"] = {"node": "baron_pit", "alive": False, "spawn_at": o["baron"]["spawn_s"],
                                    "respawn": o["baron"]["respawn_s"], "until": None}
        game.objectives["elder"] = {"node": "dragon_pit", "alive": False, "spawn_at": None,
                                    "respawn": o["elder_dragon"]["respawn_s"], "until": None}
        game.obj_taken["baron"] = {100: 0, 200: 0}
        game.obj_taken["elder"] = {100: 0, 200: 0}
        self.soul = {100: False, 200: False}
        self.buff_until = {"baron": {100: -1.0, 200: -1.0}, "elder": {100: -1.0, 200: -1.0}}
        self.nexus = {T: [float(self.p["nexus_turrets_hp"]), float(self.p["nexus_hp"])] for T in (100, 200)}
        self.inhib_down_at = {T: {} for T in (100, 200)}   # 라인 → 깨진 시각
        self.surr = load_json("sim", "surrender.json")["coef"]
        self.next_minute = 60

    # -------------------------------------------------------------- 조회
    def buff(self, name, team):
        return self.g.t < self.buff_until[name][team]

    def gold_diff(self, team):
        g = self.g
        return sum((1 if c.team == team else -1) * c.total_gold for c in g.champs)

    def state(self, team):
        d = self.gold_diff(team)
        th = self.p["ahead_gold"]
        return "ahead" if d >= th else "behind" if d <= -th else "even"

    def inhib_down(self, team, lane):
        return lane in self.inhib_down_at[team]

    def siege_mult(self, team):
        return (self.p["baron_siege_mult"] if self.buff("baron", team) else 1.0) * (self.p.get("soul_siege_mult", 1.0) if self.soul[team] else 1.0)

    def push_mult(self, team):
        return (self.p["baron_push_mult"] if self.buff("baron", team) else 1.0) * (self.p.get("soul_push_mult", 1.0) if self.soul[team] else 1.0)

    def death_mult(self):
        d = self.p["death_timer"]
        t = self.g.t / 60
        if t <= d["start_min"]:
            return 1.0
        return 1.0 + (d["max_mult"] - 1.0) * min(1.0, (t - d["start_min"]) / (d["max_at_min"] - d["start_min"]))

    # -------------------------------------------------------------- 오브젝트
    def epic_hp(self, name, lv):
        o = self.g.rules.objectives
        if name == "baron":
            lo, hi = o["baron"]["stats_v26_1"]["hp"]
            return lo + (hi - lo) * max(0.0, min(1.0, (lv - 11) / 7))
        return 11500 + 575 * max(0, lv - 13) + self.p["elder_hp_per_min"] * max(0.0, self.g.t / 60 - 20)

    def can_start(self, c, name):
        """규칙 봇 정글러가 바론·장로를 시작하는 조건(kk 확정 기본값). 맵핵 금지: 적 사망은 전체 알림, 시야는 우리 팀 것만."""
        g = self.g
        if name not in ("baron", "elder"):
            return True
        allies = sum(1 for m in g.champs if m.team == c.team and m.alive(g.t))
        dead = sum(1 for m in g.champs if m.team != c.team and not m.alive(g.t))
        if allies < self.p["min_allies"]:
            return False
        if name == "elder":
            return dead >= 1 or self.state(c.team) != "behind"
        st = self.state(c.team)
        if st == "ahead":
            node, seen = g.enemy_jgl_seen[c.team]
            far = node is not None and g.t - seen <= 20 and g.map.dist(node, "baron_pit") >= self.p["far_jungler"]
            return dead >= 2 or far
        if st == "even":
            return dead >= 1 and "baron_pit" not in g.vision(300 - c.team)
        return dead >= 2

    def respond(self, team, name):
        """적이 바론·장로를 칠 때 다투러 가는지(kk 기본값): 앞서거나 비슷하면 다툼, 뒤지면 3명 이상 살아 있을 때만
        (장로는 영혼 없는 팀이면 다툼, 2명 이상 열세면 포기)."""
        g = self.g
        alive = sum(1 for m in g.champs if m.team == team and m.alive(g.t))
        foes = sum(1 for m in g.champs if m.team != team and m.alive(g.t))
        if name == "elder":
            return alive >= foes - 1
        return self.state(team) != "behind" or alive >= 3

    def on_kill(self, c, name, group):
        g = self.g
        g_obj = g.rules.objectives
        T = c.team
        if name == "dragon":
            if g.obj_taken["dragon"][T] >= 4 and not any(self.soul.values()):
                self.soul[T] = True
                g.objectives["dragon"]["respawn"] = None
                g.objectives["dragon"]["spawn_at"] = None   # 영혼 뒤 원소 용은 더 안 나옴(finish_objective가 먼저 잡아 둔 리젠 취소)
                g.objectives["elder"]["spawn_at"] = g.t + g_obj["elder_dragon"]["first_spawn_after_soul_s"]
                g.events.append({"t": g.t, "type": "soul", "team": T})
            return
        if name not in ("baron", "elder"):
            return
        r = g_obj["baron"]["rewards"] if name == "baron" else g_obj["elder_dragon"]["rewards"]
        g.give_gold(c, r["kill_gold"])
        for m in g.champs:
            if m.team == T and m.alive(g.t):
                g.give_gold(m, r["global_gold"])
                g.give_xp(m, r["global_xp"])
        dur = g_obj["baron"]["buff_duration_s"] if name == "baron" else g_obj["elder_dragon"]["buff_duration_s"]
        self.buff_until[name][T] = g.t + dur
        if name == "baron":
            self.push_lane(T)

    # -------------------------------------------------------------- 라인
    def push_lane(self, T):
        """바론 버프 중 라이너가 모일 라인: 상대 맨 앞 구조물이 가장 깊이 들어간 라인(같으면 미드)."""
        lanes = self.g.lanes
        def depth(ln):
            i = lanes.front(300 - T, ln)
            return 9 if i is None else i
        best = max(("mid", "bot", "top"), key=depth)
        for m in self.g.champs:
            if m.team == T and m.role != "JUNGLE":
                m.lane_override = best
                m.group_until = self.buff_until["baron"][T]

    def late_lanes(self):
        """20분 뒤 매 분 라이너 라인 배치(kk 기본값). 바론 버프 중인 팀은 push_lane이 정한 대로."""
        g = self.g
        if g.t < self.p["group_after_s"]:
            return
        for T in (100, 200):
            if self.buff("baron", T):
                continue
            st = self.state(T)
            for m in g.champs:
                if m.team != T or m.role == "JUNGLE" or (m.task and m.task.get("kind") != "roaming"):
                    continue
                if st == "behind":
                    m.lane_override = None
                elif st == "ahead" and m.role == "TOP":
                    m.lane_override = None   # 사이드 1명
                else:
                    m.lane_override = "mid"
                m.group_until = g.t + 60

    # -------------------------------------------------------------- 틱
    def tick(self):
        g = self.g
        bonus = {T: (self.p["baron_fight"] if self.buff("baron", T) else 0.0)
                    + (self.p["elder_fight"] if self.buff("elder", T) else 0.0)
                    + (self.p["soul_fight"] if self.soul[T] else 0.0) for T in (100, 200)}
        for c in g.champs:
            c.fight_bonus = bonus[c.team]
        for T in (100, 200):
            for ln, at in list(self.inhib_down_at[T].items()):
                if g.t - at >= self.p["inhib_respawn_s"]:
                    g.lanes.towers[T][ln][3] = float(g.lanes.p["plates_per_turret"])
                    del self.inhib_down_at[T][ln]
                    g.events.append({"t": g.t, "type": "inhib_respawn", "team": T, "lane": ln})
        if g.t >= self.next_minute:
            self.next_minute += 60
            self.late_lanes()
            self.maybe_surrender()

    def maybe_surrender(self):
        g = self.g
        if g.t < 900 or g.ended is not None:
            return
        d = self.gold_diff(100)
        behind = 200 if d > 0 else 100
        s = self.surr
        x = s["intercept"] + s["gold_deficit_k"] * abs(d) / 1000 + s["minute_after_15"] * (g.t / 60 - 15) + self.p.get("surrender_shift", 0.0)
        if g.rng.random() < 1 / (1 + math.exp(-x)):
            self.end(300 - behind, "surrender")

    def end(self, winner, how):
        g = self.g
        g.ended = winner
        g.events.append({"t": g.t, "type": "game_end", "winner": winner, "how": how})

    # -------------------------------------------------------------- 넥서스 공성(lanes.siege가 부름)
    def siege_nexus(self, att, ln, dmg, here):
        g = self.g
        dfn = 300 - att
        if not self.inhib_down(dfn, ln):
            return
        nx = self.nexus[dfn]
        i = 0 if nx[0] > 0 else 1
        before = nx[i]
        nx[i] = max(0.0, before - dmg * self.p["nexus_tier_mult"][i])
        if nx[i] <= 0 < before:
            g.bump_info()
            g.events.append({"t": g.t, "type": "nexus_turrets" if i == 0 else "nexus", "team": att, "lane": ln})
            if i == 0:
                for c in g.champs:
                    if c.team == att:
                        g.give_gold(c, self.p["nexus_turret_gold_global"])
                g.wave[ln] = 0.5
            else:
                self.end(att, "nexus")
