from .example32 import example32, ExactFields
from .manufactured import manufactured_darcy, manufactured_contrast
from .wells import make_wells, WellConfig


def make_benchmark(name, **kwargs):
    aliases={"test1":"manufactured_darcy","test2":"manufactured_contrast","test3":"double_well",
             "test4":"deterministic_channel","test5":"random_channel"}
    name=aliases.get(name,name)
    if name=="example32": return example32()
    if name=="manufactured_darcy": return manufactured_darcy()
    if name=="manufactured_contrast": return manufactured_contrast()
    if name in ("double_well","deterministic_channel","random_channel"):
        return make_wells(kind=name,**kwargs)
    raise ValueError(f"Unknown benchmark {name}")
