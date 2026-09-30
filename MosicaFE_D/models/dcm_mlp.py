"""PyTorch is imported only when a neural field is constructed."""
import numpy as np


class DCMField:
    @classmethod
    def mlp(cls,width=80,depth=3,activation="tanh",output="sigmoid",dtype="float64",device="cpu",seed=0):
        try:
            import torch
            from torch import nn
        except ImportError as exc:
            raise ImportError("Install MosicaFE_D[dcm] or use the AI4Sci conda environment") from exc
        if dtype not in ("float32","float64") or activation not in ("tanh","relu","silu") or output not in ("sigmoid","linear"):
            raise ValueError("Unsupported network configuration")
        if any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v<1 for v in (width,depth)):
            raise ValueError('Network width and depth must be positive integers')
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        torch.manual_seed(seed)
        act={"tanh":nn.Tanh,"relu":nn.ReLU,"silu":nn.SiLU}[activation]
        layers=[]; inputs=2
        for _ in range(depth):
            layers.extend([nn.Linear(inputs,width),act()]); inputs=width
        layers.append(nn.Linear(inputs,1))
        if output=="sigmoid": layers.append(nn.Sigmoid())
        self=cls(); self.dtype=getattr(torch,dtype); self.device=torch.device(device)
        self.module=nn.Sequential(*layers).to(device=self.device,dtype=self.dtype)
        self.metadata=dict(width=width,depth=depth,activation=activation,output=output,dtype=dtype,device=str(device),seed=seed)
        return self

    def tensor(self,x):
        import torch
        return torch.as_tensor(x,dtype=self.dtype,device=self.device)

    def __call__(self,x):
        import torch
        with torch.no_grad():
            return self.module(self.tensor(np.atleast_2d(x))).squeeze(-1).cpu().numpy()

    def save(self,path):
        import torch
        torch.save({"metadata":self.metadata,"state_dict":self.module.state_dict()},path)

    @classmethod
    def load(cls,path,device="cpu"):
        import torch
        data=torch.load(path,map_location=device,weights_only=True)
        meta=dict(data["metadata"],device=device)
        net=cls.mlp(**meta); net.module.load_state_dict(data["state_dict"])
        return net
