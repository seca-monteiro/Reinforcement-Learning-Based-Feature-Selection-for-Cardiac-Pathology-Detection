"""Predictors, hyperparameters and experiment definitions."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "dataset.parquet"
RESULTS = ROOT / "results"

PATIENT_ID = "id_paciente"
PATIENT_TYPE = "tipo_aciente"  # spelled this way in the source database
CHILD = 2
QUALITY = "quality"
DIAGNOSIS = "DIAG_FINAL"
ECHOCARDIOGRAM = "eco_resultado"
MURMUR = "sopros"
MUNICIPALITY = "municipio_origem"

PREDICTORS = [
    # Demographic
    PATIENT_TYPE, "sexo", "faixa_etaria", "etnia_paciente", MUNICIPALITY,
    "etnia_mae", "escolaridade_mae",
    # Clinical history and measurements
    "ant_problemas_ao_nascer", "ef_peso", "ef_altura", "ef_fc", "ef_sat_msd",
    "ef_temperatura", "ef_circ_cervical", "ef_circ_braqueal",
    "ef_circ_toracica", "ef_circ_abdominal", "ef_pas", "ef_pad",
    # Clinical examination
    "tipo_exame", "estado_geral", "pele", "padrao_respiratorio",
    "ausculta_pulmonar", "abdomen", "perfusao", "pulsos_perifericos",
    "precordio", "ausculta_cardiaca", "b1", "b2", "b3", "b4", MURMUR,
    # Socioeconomic
    "residencia", "tipo_residencia", "tempo_moradia_casa", "abastecimento",
    "tratamento_agua", "iluminacao", "beneficio", "consanguinidade",
]

TRAINING_STEPS = 300_000

RL_PARAMS = {
    "ppo": dict(
        learning_rate=3e-4, n_steps=2048, batch_size=64, gamma=0.99,
        gae_lambda=0.95, clip_range=0.2, ent_coef=0.05,
    ),
    "a2c": dict(
        learning_rate=7e-4, n_steps=15, gamma=0.99, gae_lambda=0.95,
        ent_coef=0.15,
    ),
    "dqn": dict(
        learning_rate=1e-4, buffer_size=50_000, learning_starts=10_000,
        batch_size=32, gamma=0.99, exploration_fraction=0.3,
        exploration_final_eps=0.05,
    ),
}


@dataclass(frozen=True)
class Experiment:
    """One experimental condition. The defaults are the main configuration."""

    target: str = DIAGNOSIS
    include_pregnant: bool = False
    excluded: tuple = ()
    training_quality: str = "no_trash"  # "all", "no_trash" or "no_doubts"
    reward: str = "balanced_accuracy"  # "balanced_accuracy", "f1" or "roc_auc"
    terminal_reward_only: bool = False
    can_stop: bool = False
    k: int = 15
    algorithms: tuple = ("ppo",)
    partitions: tuple = tuple(range(10))
    seeds: tuple = tuple(range(3))


ALL_RL = ("ppo", "a2c", "dqn")

EXPERIMENTS = {
    "main": Experiment(algorithms=ALL_RL),
    "fixed_partition": Experiment(
        algorithms=ALL_RL, partitions=(42,), seeds=tuple(range(20))
    ),
    "without_murmur": Experiment(algorithms=ALL_RL, excluded=(MURMUR,)),
    "echocardiogram": Experiment(algorithms=ALL_RL, target=ECHOCARDIOGRAM),
    "reward_f1": Experiment(reward="f1"),
    "reward_auc": Experiment(reward="roc_auc"),
    "reward_terminal": Experiment(terminal_reward_only=True),
    "k10": Experiment(k=10),
    "k20": Experiment(k=20),
    "can_stop": Experiment(can_stop=True),
    "without_municipality": Experiment(excluded=(MUNICIPALITY,)),
    "quality_all": Experiment(training_quality="all", seeds=(0,)),
    "quality_no_doubts": Experiment(training_quality="no_doubts", seeds=(0,)),
    "with_pregnant": Experiment(include_pregnant=True),
}
