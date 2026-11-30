"""P0 and surgical ablations; no conditional joint-feature branch."""
import torch
from torch import nn
from .base_model import InteractionSolubilityAFP, SOURCE_ENCODER_MODULE_PATH

VARIANTS=('P0','no_pretrain','no_interaction','no_logS','pretrained_full')
METHOD_VARIANTS={'API':VARIANTS,'random':VARIANTS}


class AblationAFP(InteractionSolubilityAFP):
    def __init__(self,config):
        variant=config.get('variant','P0')
        if variant not in VARIANTS:
            raise ValueError('Unknown ablation variant')
        if variant in ('no_pretrain','pretrained_full') and config.get('finetune_mode')!='full':
            raise ValueError('Scratch and matched pretrained control must train the encoder')
        # Construct all common modules in exactly the original P0 RNG order.
        base=dict(config);base['final_input_dim']=388
        super().__init__(base)
        self.variant=variant
        self.numeric_dim=2 if variant=='no_logS' else 4
        self.use_pretraining=variant!='no_pretrain'
        self.use_interaction=variant!='no_interaction'
        for key,value in [('numeric_dim',self.numeric_dim),('use_pretraining',self.use_pretraining),
                          ('use_interaction',self.use_interaction)]:
            if key in config and config[key]!=value:
                raise ValueError('Inconsistent architecture field: '+key)
        if self.numeric_dim==2:
            old=self.head[0]
            with torch.random.fork_rng(devices=[]):
                replacement=nn.Linear(386,128)
            with torch.no_grad():
                replacement.weight.copy_(old.weight[:,:386])
                replacement.bias.copy_(old.bias)
            self.head[0]=replacement
        if not self.use_interaction:
            for name in ('condition','down_projection','role_A','role_B','gamma_A','beta_A',
                         'gamma_B','beta_B','cross_A_from_B','cross_B_from_A','up_A','up_B','cross_dropout'):
                delattr(self,name)
        self._architecture['final_input_dim']=384+self.numeric_dim

    def configure_finetuning(self, mode):
        if mode not in ('frozen', 'full'):
            raise ValueError('Expected frozen or full AFP policy')
        self._finetune_mode = mode
        self.encoder.requires_grad_(mode == 'full')
        self.train(self.training)

    def architecture_config(self):
        return {**super().architecture_config(),'variant':self.variant,'numeric_dim':self.numeric_dim,
                'use_pretraining':self.use_pretraining,'use_interaction':self.use_interaction}

    def load_pretrained_encoder(self,*args,**kwargs):
        if not self.use_pretraining:
            raise RuntimeError('The scratch ablation must never load pretrained weights')
        return super().load_pretrained_encoder(*args,**kwargs)

    def forward(self,a,b,solvent_fp,numeric,return_attention=False):
        if self.use_interaction:
            return super().forward(a,b,solvent_fp,numeric,return_attention)
        if return_attention and self.training:
            raise ValueError('Attention export is eval-only')
        n=len(solvent_fp)
        if solvent_fp.shape!=(n,2048) or numeric.shape!=(n,self.numeric_dim) or n<1:
            raise ValueError('Unexpected solvent or numeric dimensions')
        if solvent_fp.dtype!=torch.float32 or numeric.dtype!=torch.float32:
            raise TypeError('Inputs must be float32')
        self._check_graph(a,n);self._check_graph(b,n)
        h_a,h_b=self.encoder.encode_atoms(a),self.encoder.encode_atoms(b)
        # Native AFP molecular readout is retained, without inter-molecule updates.
        g_a,alpha_a=self._readout(h_a,a.batch,return_attention)
        g_b,alpha_b=self._readout(h_b,b.batch,return_attention)
        prediction=self.head(torch.cat([g_a,g_b,self.solvent(solvent_fp),numeric],dim=1)).squeeze(-1)
        if not return_attention:
            return prediction
        return prediction,dict(alpha_A=alpha_a.detach(),alpha_B=alpha_b.detach(),
            cross_A_from_B=None,cross_B_from_A=None,ptr_A=a.ptr.detach(),ptr_B=b.ptr.detach(),
            batch_A=a.batch.detach(),batch_B=b.batch.detach())


# Public name for the complete model; legacy class also supports optional ablations.
CoCrySol = AblationAFP
