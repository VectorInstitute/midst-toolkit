import pickle
import io


class CustomUnpickler(pickle.Unpickler):
    """
    Custom unpickler to handle module path changes when loading ClavaDDPM models.
    """
    def __init__(self, file, device='cuda'):
        super().__init__(file)
        self.device = device

    def find_class(self, module, name):
        if self.device == 'cpu' and (module, name) == ('torch.storage', '_load_from_bytes'):
            import torch
            return lambda b: torch.load(io.BytesIO(b), map_location='cpu', weights_only=False)
        if module.startswith("midst_competition.multi_table_ClavaDDPM"):
            module = module.replace(
                "midst_competition.multi_table_ClavaDDPM",
                "midst_models.multi_table_ClavaDDPM", 1,
            )
        elif module.startswith("midst_competition.single_table_ClavaDDPM"):
            module = module.replace(
                "midst_competition.single_table_ClavaDDPM",
                "midst_models.single_table_TabDDPM", 1,
            )
        else:
            if module.startswith("tab_ddpm"):
                module = "midst_models.multi_table_ClavaDDPM." + module
            elif module.startswith("lib"):
                module = "midst_models.multi_table_ClavaDDPM." + module
            elif module.startswith("pipeline_utils"):
                module = "midst_models.multi_table_ClavaDDPM." + module
        return super().find_class(module, name)
