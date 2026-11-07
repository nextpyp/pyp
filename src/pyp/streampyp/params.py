
from __future__ import annotations

import sys
import toml

from typing import Optional, List, Dict, Any

from pyp.system.logging import logger

def make_full_id(tab_id: str, arg_id: str) -> str:
    return f'{tab_id}_{arg_id}'


class ParamsArg:

    def __init__(self, config: ParamsConfig, tab_id: str, arg_id: str):
        self._config = config
        self.tab_id = tab_id
        self.arg_id = arg_id

    def _arg_config(self) -> Dict[str, Any]:
        return self._config._config['tabs'][self.tab_id][self.arg_id]

    def full_id(self) -> str:
        return make_full_id(self.tab_id, self.arg_id)

    def type(self) -> str:
        return self._arg_config()['type']

    def copy_to_new_block(self) -> bool:
        return self._arg_config().get('copyToNewBlock', True)

    def default_arg(self) -> Optional[ParamsArg]:

        try:
            d = self._arg_config()['default']
        except KeyError:
            return None

        # look for a ref default
        try:
            ref = d['ref']
        except (KeyError, TypeError):
            return None

        # found one: resolve the source
        return self._config.arg(make_full_id(self.tab_id, ref))

    def default_value(self) -> Optional[Any]:

        try:
            d = self._arg_config()['default']
        except KeyError:
            return None

        # look for a ref default
        try:
            _ = d['ref']
        except (KeyError, TypeError):
            # default is value, not a ref: return the value
            return self.check(d)

        # default is a ref, not a value: return nothing
        return None

    def check(self, value: Any) -> Any:

        arg_type = self.type()

        if arg_type == 'bool':
            if isinstance(value, bool):
                return value
            else:
                raise Exception(f'unexpected type {type(value)} for arg {self.full_id}, expected bool')

        elif arg_type == 'int':
            if isinstance(value, int):
                return value
            else:
                raise Exception(f'unexpected type {type(value)} for arg {self.full_id}, expected int')

        elif arg_type == 'float':
            if isinstance(value, float):
                return value
            elif isinstance(value, int):
                # "promote" to float
                return float(value)
            else:
                raise Exception(f'unexpected type {type(value)} for arg {self.full_id}, expected float')

        elif arg_type == 'float2':
            if isinstance(value, list):
                # check the types for the x,y coords
                if isinstance(value[0], float):
                    x = value[0]
                elif isinstance(value[0], int):
                    x = float(value[0])
                else:
                    raise Exception(f'unexpected type {type(value[0])} for x coordinate in arg {self.full_id}, expected float')
                if isinstance(value[1], float):
                    y = value[1]
                elif isinstance(value[1], int):
                    y = float(value[1])
                else:
                    raise Exception(f'unexpected type {type(value[1])} for x coordinate in arg {self.full_id}, expected float')
                return [x, y]
            else:
                raise Exception(f'unexpected type {type(value)} for arg {self.full_id}, expected [float]')

        elif arg_type == 'str':
            if isinstance(value, str):
                return value
            else:
                raise Exception(f'unexpected type {type(value)} for arg {self.full_id}, expected str')

        elif arg_type == 'enum':
            if isinstance(value, str):
                # check that the value matches the enum values
                enum_values = self._arg_config()['enum'].keys()
                if value in enum_values:
                    return value
                else:
                    raise Exception(f'unexpected value {value} for arg {self.full_id}, expected one of {list(enum_values)}')
            else:
                raise Exception(f'unexpected type {type(value)} for arg {self.full_id}, expected str')

        elif arg_type == 'path':
            if isinstance(value, str):
                return value
            else:
                raise Exception(f'unexpected type {type(value)} for arg {self.full_id}, expected str')

        else:
            raise Exception(f'unrecognized arg type: {arg_type}')


DEFAULT_CONFIG_PATH = "/opt/pyp/config/pyp_config.toml"


class ParamsConfig:

    @classmethod
    def from_str(cls, content: str) -> ParamsConfig:
        return cls(toml.loads(content))

    @classmethod
    def from_file(cls, path: str = DEFAULT_CONFIG_PATH) -> ParamsConfig:
        """
        Parameters
        ----------
        path:
            Path to the TOML config file

        Returns
        -------
        A class to make querying the parameters config easier
        """
        with open(path, 'r') as f:
            return cls.from_str(f.read())

    def __init__(self, config: Dict[str, Any]):

        self._config = config

        # make an index for the args by full_id
        self._full_ids = {}
        tabs = None
        try:
            tabs = self._config['tabs']
        except KeyError:
            logger.warn("Skipping indexing of params: No tabs defined in config")
        if tabs is not None:
            for tab_id, tab in [(k, v) for (k, v) in tabs.items() if not k.startswith('_')]:
                for arg_id, arg in [(k, v) for k, v in tab.items() if not k.startswith('_')]:
                    self._full_ids[f'{tab_id}_{arg_id}'] = (tab_id, arg_id)

    def args(self) -> List[ParamsArg]:
        return [ParamsArg(self, tab_id, arg_id) for tab_id, arg_id in self._full_ids.values()]

    def arg(self, full_id: str) -> Optional[ParamsArg]:
        try:
            tab_id, arg_id = self._full_ids[full_id]
        except KeyError:
            return None
        return ParamsArg(self, tab_id, arg_id)

    def blocks(self) -> Dict[str, Any]:
        return self._config.get("blocks") or {}

    def block_owned_tabs(self, block_id: Optional[str]) -> Optional[set]:
        """Tabs this block owns (tabs + forwarded_tabs), or None if unknown."""
        resolved = resolve_pyp_block_id(block_id, self.blocks())
        if not resolved:
            return None
        block = self.blocks().get(resolved) or {}
        owned = set(block.get("tabs") or [])
        owned.update(block.get("forwarded_tabs") or [])
        return owned


# Relion GUI tabs that must not leak another job type's schema defaults.
RELION_GUI_TABS = frozenset(
    {
        "relion_initial_ctf",
        "relion_initial_optimize",
        "relion_initial_compute",
        "relion_gui_io",
        "relion_gui_ref",
        "relion_gui_ctf",
        "relion_gui_optim",
        "relion_gui_sampling",
        "relion_gui_autosampling",
        "relion_gui_helix",
        "relion_gui_compute",
        "relion_gui_ctfrefine_fit",
        "relion_gui_polish_io",
        "relion_gui_polish_train",
        "relion_gui_polish_polish",
        "relion_classify_ctf",
        "relion_classify_sampling",
        "relion_classify_helix",
        "relion_classify_optimize",
        "helix_inimodel2d",
    }
)

# micromon_block (hyphen or underscore) → pyp_config block id
_MICROMON_TO_PYP_BLOCK = {
    "tomo-new-coarse-refinement": "tomo_new_coarse_refine",
    "tomo_new_coarse_refinement": "tomo_new_coarse_refine",
    "sp-initial-refine-relion": "spr_initial_refine_relion",
    "spr_initial_refine_relion": "spr_initial_refine_relion",
    "tomo-initial-refine-relion": "tomo_initial_refine_relion",
    "tomo_initial_refine_relion": "tomo_initial_refine_relion",
    "sp-relion-refinement": "spr_relion_refine",
    "spr_relion_refine": "spr_relion_refine",
    "tomo-relion-refinement": "tomo_relion_refine",
    "tomo_relion_refine": "tomo_relion_refine",
    "sp-relion-class3d": "spr_relion_class3d",
    "spr_relion_class3d": "spr_relion_class3d",
    "tomo-relion-class3d": "tomo_relion_class3d",
    "tomo_relion_class3d": "tomo_relion_class3d",
    "sp-class2d-refinement": "spr_class_refine",
    "spr_class_refine": "spr_class_refine",
    "sp-helix-inimodel2d": "spr_helix_inimodel2d",
    "spr_helix_inimodel2d": "spr_helix_inimodel2d",
    "sp-relion-ctfrefine": "spr_relion_ctfrefine",
    "spr_relion_ctfrefine": "spr_relion_ctfrefine",
    "sp-relion-polish": "spr_relion_polish",
    "spr_relion_polish": "spr_relion_polish",
    "sp-coarse-refinement": "spr_coarse_refine",
    "sp_coarse_refinement": "spr_coarse_refine",
    "sp-fine-refinement": "spr_fine_refine",
    "sp_fine_refinement": "spr_fine_refine",
    "sp-flexible-refinement": "spr_flexible_refine",
    "sp_flexible_refinement": "spr_flexible_refine",
    "sp-image-handler": "spr_tomo_image_handler",
    "spr_tomo_image_handler": "spr_tomo_image_handler",
    "sp-helix-toolbox": "spr_helix_toolbox",
    "spr_helix_toolbox": "spr_helix_toolbox",
    "sp-stack-handler": "spr_tomo_stack_handler",
    "spr_tomo_stack_handler": "spr_tomo_stack_handler",
    "sp-relion-extract": "spr_relion_extract",
    "sp_relion_extract": "spr_relion_extract",
}


# Block identity. These differ on every downstream block and are not pipeline edits.
_PIPELINE_IDENTITY_KEYS = frozenset({
    "micromon_block",
    "data_parent",
    "data_set",
    "refine_dataset",
    "data_import",
})

# pyp_csp.sh passes -csp_no_stacks. A parent project must not turn that off.
_LAUNCH_SWITCH_KEYS = frozenset({
    "csp_no_stacks",
})


def primary_block_tabs(config: Optional["ParamsConfig"], block_id: Optional[str]) -> set:
    """Tabs listed on the block itself, not forwarded tabs."""
    if config is None or not block_id:
        return set()
    resolved = resolve_pyp_block_id(block_id, config.blocks())
    if not resolved:
        return set()
    block = config.blocks().get(resolved) or {}
    return set(block.get("tabs") or [])


def inherit_unspecified_parent_parameters(parameters, parent_parameters, explicit_keys, config):
    """Copy parent values for settings this block did not set.

    Parsing a website parameter file fills schema defaults for every missing
    key. On a downstream block those defaults are not edits, but the force
    check treats them as changes and re-runs movie alignment, tilt-series
    alignment, CTF, and tomogram reconstruction. Keys written in the website
    file still win. Keys on tabs this block owns keep the parsed value, so
    resetting one of those controls to its schema default is preserved.
    """
    if not isinstance(parameters, dict) or not isinstance(parent_parameters, dict):
        return parameters
    if not parameters.get("data_parent") or parameters.get("data_import"):
        return parameters
    if str(parent_parameters.get("micromon_block") or "").endswith("-session"):
        return parameters

    owned_tabs = primary_block_tabs(config, parameters.get("micromon_block"))
    for key, value in parent_parameters.items():
        if key in explicit_keys or key in _PIPELINE_IDENTITY_KEYS or key in _LAUNCH_SWITCH_KEYS:
            continue
        arg = config.arg(key) if config is not None else None
        if arg is not None and (
            arg.tab_id in owned_tabs or not arg.copy_to_new_block()
        ):
            continue
        parameters[key] = value
    return parameters


def resolve_pyp_block_id(block_id: Optional[str], blocks: Optional[Dict[str, Any]] = None) -> Optional[str]:
    if not block_id:
        return None
    mapped = _MICROMON_TO_PYP_BLOCK.get(block_id)
    if mapped:
        return mapped
    if blocks is not None and block_id in blocks:
        return block_id
    underscored = block_id.replace("-", "_")
    if blocks is not None and underscored in blocks:
        return underscored
    # Website ids say "refinement". The pyp block id says "refine".
    spr_source = underscored
    for suffix, replacement in (
        ("_refinement_after", "_refine_after"),
        ("_refinement", "_refine"),
    ):
        if underscored.endswith(suffix):
            alias = underscored[: -len(suffix)] + replacement
            if blocks is None or alias in blocks:
                return alias
            spr_source = alias
            break
    # Website single-particle ids use an "sp-" prefix. The config block uses "spr_".
    if spr_source.startswith("sp_") and blocks is not None:
        spr = "spr_" + spr_source[len("sp_"):]
        if spr in blocks:
            return spr
    return _MICROMON_TO_PYP_BLOCK.get(underscored) or None


def get_params_file_path(args: Optional[List[str]] = None) -> Optional[str]:
    """
    Parameters
    ----------
    args:
        The CLI args to process, defaults to `sys.argv`

    Returns
    -------
    If there's exactly one CLI argument of the form `-params_file=<path>` or `--params_file=<path>`,
    then returns <path>. Otherwise, returns None.
    """

    if args is None:
        args = sys.argv

    arg = args[-1]

    arg_name = 'params_file'
    if arg.startswith(f'-{arg_name}='):
        return arg[len(arg_name) + 2:]
    elif arg.startswith(f'--{arg_name}='):
        return arg[len(arg_name) + 3:]
    else:
        return None


def parse_params_from_file(config: ParamsConfig, path: str) -> Dict[str, Any]:
    """
    Parameters
    ----------
    config:
        the parameters configuration
    path:
        the path to the parameter file

    Returns
    -------
    The parameters read from the file, with any missing values filled in by default values
    """
    with open(path, 'r') as f:
        return parse_params_from_str(config, f.read())


def parse_params_from_str(config: ParamsConfig, content: str) -> Dict[str, Any]:
    """
    Parameters
    ----------
    config:
        the parameters configuration
    content:
        The content of the TOML file containing the parameters

    Returns
    -------
    The parameters read from the content string, with any missing values filled in by default values
    """

    # parse the parameters file
    params_toml = toml.loads(content)

    # convert the params from TOML format to a dict of the expected value types
    params = {}
    for full_id, value in params_toml.items():

        # lookup the param config, if any
        arg = config.arg(full_id)
        if arg is not None:

            # have a configured param, check the type
            params[full_id] = arg.check(value)

        else:

            # no configured param, just pass the value through and hope the existing type makes sense
            params[full_id] = value

    # insert default values for missing params
    owned_tabs = config.block_owned_tabs(params.get("micromon_block"))
    for arg in config.args():

        # if arg has a value already, skip it
        if arg.full_id() in params:
            continue

        # Do not inject another Relion job type's schema defaults into this job.
        if (
            owned_tabs is not None
            and arg.tab_id in RELION_GUI_TABS
            and arg.tab_id not in owned_tabs
        ):
            continue

        while True:

            # look for a default value
            d = arg.default_value()
            if d is not None:
                params[arg.full_id()] = d
                break

            # look for a default reference
            default_arg = arg.default_arg()
            if default_arg is not None:
                if default_arg.full_id() in params:
                    # source arg has value: use that
                    params[arg.full_id()] = params[default_arg.full_id()]
                    break
                else:
                    # source arg has no value: recurse
                    arg = default_arg
                    continue

            # no default: use a None value to avoid KeyErrors
            params[arg.full_id()] = None
            break

    return params
