"""
Self-Play Module for AlphaBuilder MCTS.

Provides storage and utilities for self-play game data.
"""

from .storage import (
    # Data classes
    GameInfo,
    GameStep,
    GameSummary,
    SelectedAction,
    MCTSStats,
    # Database functions
    initialize_selfplay_db,
    save_game,
    record_step,
    update_game_final,
    load_game,
    load_game_step,
    load_all_game_steps,
    list_games,
    get_game_count,
    get_last_step,
    get_incomplete_games,
    generate_game_id,
    backpropagate_value_targets,
    record_fem_probe,
    merge_selfplay_dbs,
    inspect_selfplay_db_counts,
)

from .reward import (
    # New formula constants
    COMPLIANCE_BASE,
    COMPLIANCE_SLOPE,
    VOLUME_REFERENCE,
    VOLUME_SENSITIVITY,
    # Legacy constants (backward compatibility)
    MU_SCORE,
    SIGMA_SCORE,
    ALPHA_VOL,
    # New helper functions
    calculate_compliance_score,
    calculate_volume_bonus,
    calculate_displacement_penalty,
    # Core functions
    calculate_raw_score,
    calculate_reward,
    calculate_grace_displacement_reward,
    # Phase-specific
    get_phase1_reward,
    get_phase2_terminal_reward,
    check_structure_connectivity,
    estimate_reward_components,
    # Island analysis & PBRS shaping
    analyze_structure_islands,
    calculate_island_penalty,
    get_reward_with_island_penalty,
    calculate_connectivity_reward,
    calculate_pbrs_potential,
    compute_geodesic_load_distance,
    compute_geodesic_load_distance_fields,
    get_guidance_alpha,
    reverse_engineer_compliance,
)

__all__ = [
    'GameInfo',
    'GameStep',
    'GameSummary',
    'SelectedAction',
    'MCTSStats',
    'initialize_selfplay_db',
    'save_game',
    'record_step',
    'update_game_final',
    'load_game',
    'load_game_step',
    'load_all_game_steps',
    'list_games',
    'get_game_count',
    'get_last_step',
    'get_incomplete_games',
    'generate_game_id',
    'backpropagate_value_targets',
    'record_fem_probe',
    'merge_selfplay_dbs',
    'inspect_selfplay_db_counts',
    'calculate_connectivity_reward',
    'calculate_displacement_penalty',
    'calculate_pbrs_potential',
    'compute_geodesic_load_distance',
    'compute_geodesic_load_distance_fields',
    'get_guidance_alpha',
    'reverse_engineer_compliance',
]

