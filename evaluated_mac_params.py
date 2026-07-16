###
# Author: Kai Li
# Date: 2021-06-20 01:32:22
# LastEditors: Please set LastEditors
# LastEditTime: 2025-01-12 04:31:22
###
import torch
import hydra
from ptflops import get_model_complexity_info
from rich import print
from omegaconf import OmegaConf

cfg = OmegaConf.load("configs/focusrtf.yaml")  # 改成你的配置文件名

audiomodel: torch.nn.Module = hydra.utils.instantiate(cfg.model)

with torch.cuda.device(4):
    # 创建两个输入：mixture 和 reference
    mixture = torch.randn(1, 16000).cuda()  # [B, T]
    reference = torch.randn(1, 16000).cuda()  # [B, T]
    
    total_macs = 0
    total_params = 0
    
    # 将模型移到 GPU
    model = audiomodel.cuda()
    model.eval()
    
    # 方法1: 使用自定义的 input_constructor
    def input_constructor(input_shape):
        """
        为 ptflops 构造输入
        input_shape: (1, 16000) - 但我们需要两个输入
        """
        batch, length = input_shape
        mixture = torch.randn(batch, length).cuda()
        reference = torch.randn(batch, length).cuda()
        return {"mixture": mixture, "reference": reference}
    
    with torch.no_grad():
        # 使用自定义输入构造器
        macs, params = get_model_complexity_info(
            model, 
            (1, 16000,),  # 输入shape
            as_strings=True, 
            print_per_layer_stat=True, 
            backend="pytorch",
            input_constructor=input_constructor
        )
        print(f"[bold green]MACs:[/bold green] {macs}")
        print(f"[bold blue]Params:[/bold blue] {params}")
        
        # 测试实际前向传播
        print("\n[bold yellow]Testing forward pass...[/bold yellow]")
        output = model(mixture, reference)
        print(f"[bold cyan]Output shape:[/bold cyan] {output.shape}")
