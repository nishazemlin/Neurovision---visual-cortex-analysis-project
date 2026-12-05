"""Configuration -> analysis registry.

Maps the four NeuroVision experimental configurations onto the notebook
workflows that actually support them. The mapping was established by reading
the notebooks (see docs/analysis_mapping.md), not by notebook file names:

    A  1 group, 1 feature   01 (image effect)        | 04 (which images drive cells)
    B  1 group, 2 features  01 run per feature + 00 "Are two image properties related?"
                            | 04 run per feature + 00 relationship
    C  2 groups, 1 feature  02 (group difference in image effect) | 03 (overall response)
    D  2 groups, 2 features 02 run per feature + 00 relationship | 03 (overall response)

What NO notebook provides, and therefore the site does not offer:
  * a multivariable model or a feature x feature interaction test
  * single-cell statistics (every test treats the imaging experiment as the unit)
  * response time series (the response table holds one mean value per scene)
"""

from __future__ import annotations

NB00 = "00_Image_Properties_Explorer"
NB01 = "01_One_Group_High_vs_Low_Images"
NB02 = "02_Two_Groups_Image_Effect"
NB03 = "03_Two_Groups_Overall_Response"
NB04 = "04_Which_Images_Drive_Cells"

DATASET = "allen_brain_observatory_visual_coding_natural_scenes"

# Building blocks: one per notebook workflow.
WORKFLOWS = {
    "image_effect": {
        "title": "Do high- vs low-feature images change the group's response?",
        "source_notebook": NB01,
        "source_functions": ["select_group", "get_low_high_scene_ids",
                             "get_mean_response_for_scene_list",
                             "get_low_high_experiment_summary", "paired_permutation_test"],
        "backend_functions": ["core.select_group", "core.low_high_scene_ids",
                              "core.low_high_experiment_summary",
                              "core.paired_permutation_test",
                              "service.Sci10Service.image_effect"],
        "inputs": ["cell_metadata.csv", "scene_response_matrix_naturalscenes_mean.csv",
                   "image_properties.csv"],
        "n_groups": 1, "n_features": 1,
        "parameters": ["number_of_scenes (1-59)", "depth range", "alternative", "seed",
                       "num_permutations", "custom scene groups (optional)"],
        "statistics": "paired permutation test (random sign flips), one difference per experiment",
        "outputs": ["per-experiment low/high means and difference", "observed mean difference",
                    "p-value", "null distribution"],
        "charts": ["paired_experiment_plot", "difference_strip", "null_distribution",
                   "feature_response_scatter"],
    },
    "driving_images": {
        "title": "Do the images that drive the group most differ in this feature?",
        "source_notebook": NB04,
        "source_functions": ["get_scene_table_for_experiment", "get_group_scene_table",
                             "get_top_bottom_property_summary", "paired_permutation_test"],
        "backend_functions": ["core.scene_table_for_experiment", "core.group_scene_table",
                              "core.top_bottom_property_summary",
                              "core.paired_permutation_test",
                              "service.Sci10Service.driving_images"],
        "inputs": ["cell_metadata.csv", "scene_response_matrix_naturalscenes_mean.csv",
                   "image_properties.csv"],
        "n_groups": 1, "n_features": 1,
        "parameters": ["number_of_scenes (1-59)", "depth range", "alternative", "seed",
                       "num_permutations"],
        "statistics": "paired permutation test on top-minus-bottom feature value per experiment",
        "outputs": ["per-experiment top/bottom feature means", "group scene ranking",
                    "p-value", "null distribution"],
        "charts": ["scene_ranking", "top_bottom_paired_plot", "null_distribution",
                   "feature_response_scatter"],
    },
    "group_difference": {
        "title": "Does the image effect differ between two groups?",
        "source_notebook": NB02,
        "source_functions": ["select_group", "get_low_high_experiment_summary",
                             "independent_permutation_test", "paired_permutation_test",
                             "compare_indicators"],
        "backend_functions": ["core.low_high_experiment_summary",
                              "core.independent_permutation_test",
                              "core.compare_indicators",
                              "service.Sci10Service.group_difference"],
        "inputs": ["cell_metadata.csv", "scene_response_matrix_naturalscenes_mean.csv",
                   "image_properties.csv"],
        "n_groups": 2, "n_features": 1,
        "parameters": ["number_of_scenes (1-59)", "depth ranges", "alternative", "seed",
                       "num_permutations"],
        "statistics": ("independent permutation test (group 2 minus group 1) on "
                       "per-experiment differences; each group vs zero shown for context"),
        "outputs": ["per-group experiment tables", "observed difference", "p-value",
                    "null distribution", "indicator warnings"],
        "charts": ["group_difference_strip", "null_distribution", "feature_response_scatter"],
    },
    "overall_response": {
        "title": "Do two groups differ in overall response size?",
        "source_notebook": NB03,
        "source_functions": ["get_mean_response_for_scene_list",
                             "get_best_response_for_scene_list",
                             "get_overall_experiment_summary", "independent_permutation_test"],
        "backend_functions": ["core.overall_experiment_summary",
                              "core.independent_permutation_test",
                              "service.Sci10Service.overall_response"],
        "inputs": ["cell_metadata.csv", "scene_response_matrix_naturalscenes_mean.csv"],
        "n_groups": 2, "n_features": 0,
        "parameters": ["response_measure (mean|best)", "scene list", "alternative", "seed",
                       "num_permutations"],
        "statistics": "independent permutation test on per-experiment overall response",
        "outputs": ["per-experiment response", "cell-level values (exact mode)",
                    "p-value", "null distribution"],
        "charts": ["experiment_values", "cell_histogram", "null_distribution"],
        "note": "Does not use the image feature; offered as context when two groups are selected.",
    },
    "feature_relationship": {
        "title": "Are the two image features related? (confound check)",
        "source_notebook": NB00,
        "source_functions": ["np.corrcoef (Part 4, 'Are two image properties related?')"],
        "backend_functions": ["analysis.workflows.feature_relationship"],
        "inputs": ["image_properties.csv"],
        "n_groups": 0, "n_features": 2,
        "parameters": ["number_of_scenes (to report low/high group overlap)"],
        "statistics": "Pearson correlation across the 118 images (descriptive, no test)",
        "outputs": ["r", "scatter of feature A vs feature B",
                    "overlap of the two features' low/high scene groups"],
        "charts": ["feature_scatter"],
    },
}

# Analysis types selectable per configuration. Each is a list of workflow
# runs; "per_feature" means the workflow runs once for each selected feature.
CONFIGURATIONS = {
    "A": {
        "label": "One neuron group, one image feature",
        "neuron_count": 1, "feature_count": 1,
        "analysis_types": {
            "image_effect": {"steps": [("image_effect", "per_feature")],
                             "default": True},
            "driving_images": {"steps": [("driving_images", "per_feature")]},
        },
    },
    "B": {
        "label": "One neuron group, two image features",
        "neuron_count": 1, "feature_count": 2,
        "analysis_types": {
            "image_effect": {"steps": [("feature_relationship", "once"),
                                       ("image_effect", "per_feature")],
                             "default": True},
            "driving_images": {"steps": [("feature_relationship", "once"),
                                         ("driving_images", "per_feature")]},
        },
    },
    "C": {
        "label": "Two neuron groups, one image feature",
        "neuron_count": 2, "feature_count": 1,
        "analysis_types": {
            "group_difference": {"steps": [("group_difference", "per_feature")],
                                 "default": True},
            "overall_response": {"steps": [("overall_response", "once")]},
        },
    },
    "D": {
        "label": "Two neuron groups, two image features",
        "neuron_count": 2, "feature_count": 2,
        "analysis_types": {
            "group_difference": {"steps": [("feature_relationship", "once"),
                                           ("group_difference", "per_feature")],
                                 "default": True},
            "overall_response": {"steps": [("overall_response", "once")]},
        },
    },
}

UNSUPPORTED = [
    {"component": "multivariable_model",
     "requested_by": ["B", "D"],
     "missing": ("No notebook fits a model with both features at once or tests a "
                 "feature x feature (or feature x group) interaction. The two "
                 "features are measured on natural images, so they were not "
                 "varied independently by the experiment.")},
    {"component": "single_cell_statistics",
     "requested_by": ["A", "B", "C", "D"],
     "missing": ("Every notebook averages cells within an imaging experiment and "
                 "tests across experiments. A per-cell test would be a new analysis.")},
    {"component": "response_time_series",
     "requested_by": ["A", "B", "C", "D"],
     "missing": ("scene_response_matrix_naturalscenes_mean.csv holds one mean value "
                 "per cell per scene; there are no fluorescence traces, so the 3D "
                 "encoding is static per stimulus rather than a playback over time.")},
    {"component": "recorded_cell_reconstructions",
     "requested_by": ["A", "B", "C", "D"],
     "missing": ("The 6 MICrONS Neuroglancer states require an authenticated CAVE "
                 "token (none supplied). Even when resolved, MICrONS minnie65 cells "
                 "are from a different dataset than these Allen recordings, so they "
                 "can only ever be shown as representative reconstructions.")},
]


def configuration_key(neuron_count: int, feature_count: int) -> str:
    for key, cfg in CONFIGURATIONS.items():
        if cfg["neuron_count"] == neuron_count and cfg["feature_count"] == feature_count:
            return key
    raise KeyError(f"no configuration for {neuron_count} groups x {feature_count} features")


def default_analysis_type(key: str) -> str:
    types = CONFIGURATIONS[key]["analysis_types"]
    return next(k for k, v in types.items() if v.get("default"))


def describe() -> dict:
    """Registry as served by GET /api/analyses."""
    configs = {}
    for key, cfg in CONFIGURATIONS.items():
        configs[key] = {
            "label": cfg["label"],
            "neuron_count": cfg["neuron_count"],
            "feature_count": cfg["feature_count"],
            "analysis_types": {
                name: {
                    "default": bool(spec.get("default")),
                    "steps": [{"workflow": w, "mode": m,
                               "source_notebook": WORKFLOWS[w]["source_notebook"]}
                              for w, m in spec["steps"]],
                }
                for name, spec in cfg["analysis_types"].items()
            },
            "unsupported": [u for u in UNSUPPORTED if key in u["requested_by"]],
        }
    return {"dataset": DATASET, "workflows": WORKFLOWS, "configurations": configs}
