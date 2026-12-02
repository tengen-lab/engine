use serde::{Deserialize, Serialize};

use crate::fe_search::{GameKind, GameState};
use crate::go9::{self, Go9State};
use crate::gomoku15::{self, Gomoku15State, PLAYER_BLACK};
use crate::othello8::{self, Othello8State};
use crate::xiangqi::{self, XiangqiState};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymmetryGroup {
    D4,
    Z2H,
    None,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalEngineProtocol {
    Gtp,
    Gomocup,
    UcciUci,
    None,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameDescriptor {
    pub game_id: String,
    pub display_name: String,
    pub board_rows: usize,
    pub board_cols: usize,
    pub n_cells: usize,
    pub n_actions: usize,
    pub pass_action: Option<usize>,
    pub symmetry: SymmetryGroup,
    pub external_protocol: ExternalEngineProtocol,
    pub rule_variants: Vec<String>,
    pub default_max_moves: u16,
}

/// Unified pure-Rust contract for any zero-prior board game plugin.
/// Central scheduling, replay shards, and web dashboards treat every game uniformly through this interface.
pub trait BoardGame: Send + Sync {
    fn descriptor() -> GameDescriptor
    where
        Self: Sized;

    fn initial_with_rule(default_rule: u8) -> Self
    where
        Self: Sized;

    fn reset_in_place(&mut self);
    fn current_player(&self) -> u8;
    fn ply(&self) -> u16;
    fn legal_mask_into(&self, max_moves: u16, out_mask: &mut [u8]) -> usize;
    fn step_in_place(&mut self, action: usize);

    fn step_clone(&self, action: usize) -> Self
    where
        Self: Sized;

    fn terminal_value(&self, max_moves: u16, komi: f64) -> Option<f32>;
    fn encode_tokens_into(&self, out: &mut [u8]);
    fn encode_terminal_field_pair(&self, out_even: &mut [u8], out_odd: &mut [u8]);
}

impl BoardGame for Go9State {
    fn descriptor() -> GameDescriptor {
        GameDescriptor {
            game_id: "go9".to_string(),
            display_name: "Go 9x9".to_string(),
            board_rows: go9::ROWS,
            board_cols: go9::COLS,
            n_cells: go9::N_CELLS,
            n_actions: go9::N_ACTIONS,
            pass_action: Some(go9::PASS_ACTION),
            symmetry: SymmetryGroup::D4,
            external_protocol: ExternalEngineProtocol::Gtp,
            rule_variants: vec!["tromp_taylor".to_string()],
            default_max_moves: 180,
        }
    }

    fn initial_with_rule(_default_rule: u8) -> Self {
        Go9State::initial()
    }

    fn reset_in_place(&mut self) {
        Go9State::reset_in_place(self);
    }

    fn current_player(&self) -> u8 {
        if self.is_black { 0 } else { 1 }
    }

    fn ply(&self) -> u16 {
        self.ply
    }

    fn legal_mask_into(&self, max_moves: u16, out_mask: &mut [u8]) -> usize {
        Go9State::legal_mask_into(self, max_moves, out_mask)
    }

    fn step_in_place(&mut self, action: usize) {
        Go9State::step_in_place(self, action);
    }

    fn step_clone(&self, action: usize) -> Self {
        Go9State::step_tree(self, action)
    }

    fn terminal_value(&self, max_moves: u16, komi: f64) -> Option<f32> {
        Go9State::terminal_value(self, max_moves, komi)
    }

    fn encode_tokens_into(&self, out: &mut [u8]) {
        Go9State::encode_tokens_into(self, out);
    }

    fn encode_terminal_field_pair(&self, out_even: &mut [u8], out_odd: &mut [u8]) {
        Go9State::encode_terminal_field_pair(self, out_even, out_odd);
    }
}

impl BoardGame for Gomoku15State {
    fn descriptor() -> GameDescriptor {
        GameDescriptor {
            game_id: "gomoku15_multirule".to_string(),
            display_name: "Gomoku 15x15 (Freestyle / Standard / Renju)".to_string(),
            board_rows: gomoku15::ROWS,
            board_cols: gomoku15::COLS,
            n_cells: gomoku15::N_CELLS,
            n_actions: gomoku15::N_ACTIONS,
            pass_action: None,
            symmetry: SymmetryGroup::D4,
            external_protocol: ExternalEngineProtocol::Gomocup,
            rule_variants: vec![
                "freestyle".to_string(),
                "standard".to_string(),
                "renju".to_string(),
            ],
            default_max_moves: 225,
        }
    }

    fn initial_with_rule(default_rule: u8) -> Self {
        Gomoku15State::initial_with_rule(default_rule)
    }

    fn reset_in_place(&mut self) {
        Gomoku15State::reset_in_place(self);
    }

    fn current_player(&self) -> u8 {
        if self.to_move == PLAYER_BLACK { 0 } else { 1 }
    }

    fn ply(&self) -> u16 {
        self.ply
    }

    fn legal_mask_into(&self, _max_moves: u16, out_mask: &mut [u8]) -> usize {
        Gomoku15State::legal_mask_into(self, out_mask)
    }

    fn step_in_place(&mut self, action: usize) {
        Gomoku15State::step_in_place(self, action);
    }

    fn step_clone(&self, action: usize) -> Self {
        Gomoku15State::step_clone(self, action)
    }

    fn terminal_value(&self, _max_moves: u16, _komi: f64) -> Option<f32> {
        Gomoku15State::terminal_value(self)
    }

    fn encode_tokens_into(&self, out: &mut [u8]) {
        Gomoku15State::encode_tokens_into(self, out);
    }

    fn encode_terminal_field_pair(&self, out_even: &mut [u8], out_odd: &mut [u8]) {
        Gomoku15State::encode_terminal_field_pair(self, out_even, out_odd);
    }
}

impl BoardGame for XiangqiState {
    fn descriptor() -> GameDescriptor {
        GameDescriptor {
            game_id: "xiangqi".to_string(),
            display_name: "Xiangqi 10x9 (Chinese Chess)".to_string(),
            board_rows: xiangqi::ROWS,
            board_cols: xiangqi::COLS,
            n_cells: xiangqi::N_CELLS,
            n_actions: xiangqi::N_ACTIONS,
            pass_action: None,
            symmetry: SymmetryGroup::Z2H,
            external_protocol: ExternalEngineProtocol::UcciUci,
            rule_variants: vec!["standard".to_string()],
            default_max_moves: 300,
        }
    }

    fn initial_with_rule(_default_rule: u8) -> Self {
        XiangqiState::initial()
    }

    fn reset_in_place(&mut self) {
        *self = XiangqiState::initial();
    }

    fn current_player(&self) -> u8 {
        self.stm
    }

    fn ply(&self) -> u16 {
        self.ply
    }

    fn legal_mask_into(&self, max_moves: u16, out_mask: &mut [u8]) -> usize {
        XiangqiState::legal_mask_into(self, max_moves, out_mask)
    }

    fn step_in_place(&mut self, action: usize) {
        XiangqiState::step_in_place(self, action);
    }

    fn step_clone(&self, action: usize) -> Self {
        XiangqiState::step_clone(self, action)
    }

    fn terminal_value(&self, max_moves: u16, _komi: f64) -> Option<f32> {
        XiangqiState::terminal_value(self, max_moves)
    }

    fn encode_tokens_into(&self, out: &mut [u8]) {
        XiangqiState::encode_tokens_into(self, out);
    }

    fn encode_terminal_field_pair(&self, out_even: &mut [u8], out_odd: &mut [u8]) {
        XiangqiState::encode_terminal_field_pair(self, out_even, out_odd);
    }
}

impl BoardGame for Othello8State {
    fn descriptor() -> GameDescriptor {
        GameDescriptor {
            game_id: "othello8".to_string(),
            display_name: "Othello 8x8".to_string(),
            board_rows: othello8::ROWS,
            board_cols: othello8::COLS,
            n_cells: othello8::N_CELLS,
            n_actions: othello8::N_ACTIONS,
            pass_action: Some(othello8::PASS_ACTION),
            symmetry: SymmetryGroup::D4,
            external_protocol: ExternalEngineProtocol::None,
            rule_variants: vec!["standard".to_string()],
            default_max_moves: 128,
        }
    }

    fn initial_with_rule(_default_rule: u8) -> Self {
        Othello8State::initial()
    }

    fn reset_in_place(&mut self) {
        *self = Othello8State::initial();
    }

    fn current_player(&self) -> u8 {
        ((self.me | self.opp).count_ones() as u8) & 1
    }

    fn ply(&self) -> u16 {
        (self.me | self.opp).count_ones().saturating_sub(4) as u16
    }

    fn legal_mask_into(&self, _max_moves: u16, out_mask: &mut [u8]) -> usize {
        Othello8State::legal_mask_into(self, out_mask)
    }

    fn step_in_place(&mut self, action: usize) {
        *self = Othello8State::step(self, action);
    }

    fn step_clone(&self, action: usize) -> Self {
        Othello8State::step(self, action)
    }

    fn terminal_value(&self, _max_moves: u16, _komi: f64) -> Option<f32> {
        Othello8State::terminal_value(self)
    }

    fn encode_tokens_into(&self, out: &mut [u8]) {
        Othello8State::encode_tokens_into(self, out);
    }

    fn encode_terminal_field_pair(&self, out_even: &mut [u8], out_odd: &mut [u8]) {
        Othello8State::encode_terminal_field_pair(self, out_even, out_odd);
    }
}

pub fn descriptor_for_kind(kind: GameKind) -> GameDescriptor {
    match kind {
        GameKind::Go9 => Go9State::descriptor(),
        GameKind::Gomoku15 => Gomoku15State::descriptor(),
        GameKind::Xiangqi => XiangqiState::descriptor(),
        GameKind::Othello8 => Othello8State::descriptor(),
    }
}

pub fn registered_games() -> Vec<GameDescriptor> {
    vec![
        Go9State::descriptor(),
        Gomoku15State::descriptor(),
        XiangqiState::descriptor(),
        Othello8State::descriptor(),
    ]
}

pub fn find_game_descriptor(game_id: &str) -> Option<GameDescriptor> {
    let kind = GameKind::from_name(game_id).ok()?;
    Some(descriptor_for_kind(kind))
}

impl GameState {
    pub fn current_player(&self) -> u8 {
        match self {
            GameState::Go9(s) => BoardGame::current_player(s),
            GameState::Gomoku15(s) => BoardGame::current_player(s),
            GameState::Xiangqi(s) => BoardGame::current_player(s.as_ref()),
            GameState::Othello8(s) => BoardGame::current_player(s),
        }
    }

    pub fn ply(&self) -> u16 {
        match self {
            GameState::Go9(s) => BoardGame::ply(s),
            GameState::Gomoku15(s) => BoardGame::ply(s),
            GameState::Xiangqi(s) => BoardGame::ply(s.as_ref()),
            GameState::Othello8(s) => BoardGame::ply(s),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_generic_rollout<G: BoardGame>(rule: u8, komi: f64) {
        let desc = G::descriptor();
        assert_eq!(desc.n_cells, desc.board_rows * desc.board_cols);
        assert!(desc.n_actions >= desc.n_cells);

        let mut g = G::initial_with_rule(rule);
        let mut tok = vec![0u8; desc.n_cells];
        let mut mask = vec![0u8; desc.n_actions];

        assert_eq!(g.ply(), 0);
        g.encode_tokens_into(&mut tok);
        let n_legal = g.legal_mask_into(desc.default_max_moves, &mut mask);
        assert!(n_legal > 0, "expected legal opening moves for {}", desc.game_id);

        let first_act = mask.iter().position(|&v| v != 0).unwrap();
        let next = g.step_clone(first_act);
        g.step_in_place(first_act);
        let mut tok2 = vec![0u8; desc.n_cells];
        next.encode_tokens_into(&mut tok2);
        g.encode_tokens_into(&mut tok);
        assert_eq!(tok, tok2);
        assert_eq!(g.ply(), 1);

        let _ = g.terminal_value(desc.default_max_moves, komi);
        let mut ev = vec![0u8; desc.n_cells];
        let mut od = vec![0u8; desc.n_cells];
        g.encode_terminal_field_pair(&mut ev, &mut od);

        g.reset_in_place();
        assert_eq!(g.ply(), 0);
    }

    #[test]
    fn test_registered_games_and_generic_board_trait() {
        let games = registered_games();
        assert_eq!(games.len(), 4);
        assert!(find_game_descriptor("go9").is_some());
        assert!(find_game_descriptor("gomoku15").is_some());
        assert!(find_game_descriptor("gomoku15_multirule").is_some());
        assert!(find_game_descriptor("xiangqi").is_some());
        assert!(find_game_descriptor("othello8").is_some());
        assert!(find_game_descriptor("unknown_chess").is_none());

        assert_generic_rollout::<Go9State>(0, 7.0);
        assert_generic_rollout::<Gomoku15State>(2, 0.0);
        assert_generic_rollout::<XiangqiState>(0, 0.0);
        assert_generic_rollout::<Othello8State>(0, 0.0);
    }
}
