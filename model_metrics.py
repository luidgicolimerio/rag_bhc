import time
import torch
import psutil
import os
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class ModelMetrics:
    model_name: str
    embedding_dimension: int
    model_size_mb: float
    load_time_seconds: float
    memory_usage_mb: float
    device: str
    timestamp: str
    parameters_count: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelMetricsCollector:
    def __init__(self):
        self.metrics: Dict[str, ModelMetrics] = {}
        
    def collect_metrics(self, model_name: str, model: Any, embedding_dim: int, load_time: float) -> ModelMetrics:
        """Coleta métricas do modelo carregado"""
        
        # Detecta dispositivo
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Calcula tamanho do modelo
        model_size_mb = self._get_model_size(model)
        
        # Calcula uso de memória
        memory_usage_mb = self._get_memory_usage()
        
        # Conta parâmetros se possível
        params_count = self._count_parameters(model)
        
        metrics = ModelMetrics(
            model_name=model_name,
            embedding_dimension=embedding_dim,
            model_size_mb=model_size_mb,
            load_time_seconds=load_time,
            memory_usage_mb=memory_usage_mb,
            device=device,
            timestamp=datetime.now().isoformat(),
            parameters_count=params_count
        )
        
        self.metrics[model_name] = metrics
        return metrics
    
    def _get_model_size(self, model: Any) -> float:
        """Calcula o tamanho do modelo em MB"""
        try:
            if hasattr(model, 'client') and hasattr(model.client, 'model'):
                # Para HuggingFaceEmbeddings
                actual_model = model.client.model
            elif hasattr(model, 'model'):
                actual_model = model.model
            else:
                actual_model = model
            
            param_size = sum(p.numel() * p.element_size() for p in actual_model.parameters())
            buffer_size = sum(b.numel() * b.element_size() for b in actual_model.buffers())
            size_mb = (param_size + buffer_size) / (1024 ** 2)
            return round(size_mb, 2)
        except:
            return 0.0
    
    def _get_memory_usage(self) -> float:
        """Obtém uso atual de memória do processo"""
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / (1024 ** 2)
        return round(memory_mb, 2)
    
    def _count_parameters(self, model: Any) -> Optional[int]:
        """Conta o número de parâmetros do modelo"""
        try:
            if hasattr(model, 'client') and hasattr(model.client, 'model'):
                actual_model = model.client.model
            elif hasattr(model, 'model'):
                actual_model = model.model
            else:
                actual_model = model
            
            return sum(p.numel() for p in actual_model.parameters())
        except:
            return None
    
    def get_metrics(self, model_name: str) -> Optional[ModelMetrics]:
        """Retorna métricas de um modelo específico"""
        return self.metrics.get(model_name)
    
    def get_all_metrics(self) -> Dict[str, ModelMetrics]:
        """Retorna todas as métricas coletadas"""
        return self.metrics
    
    def print_metrics(self, model_name: Optional[str] = None):
        """Imprime métricas formatadas"""
        if model_name:
            metrics = self.metrics.get(model_name)
            if metrics:
                self._print_single_metric(metrics)
        else:
            for metrics in self.metrics.values():
                self._print_single_metric(metrics)
                print("-" * 60)
    
    def _print_single_metric(self, metrics: ModelMetrics):
        """Imprime uma métrica individual"""
        print(f"Modelo: {metrics.model_name}")
        print(f"Dimensão do Embedding: {metrics.embedding_dimension}")
        print(f"Tamanho do Modelo: {metrics.model_size_mb} MB")
        print(f"Tempo de Carregamento: {metrics.load_time_seconds:.2f}s")
        print(f"Uso de Memória: {metrics.memory_usage_mb} MB")
        print(f"Dispositivo: {metrics.device}")
        if metrics.parameters_count:
            print(f"Número de Parâmetros: {metrics.parameters_count:,}")
        print(f"Timestamp: {metrics.timestamp}")


def load_model_with_metrics(model_name: str, embeddings_class, collector: ModelMetricsCollector, **kwargs) -> tuple:
    """
    Carrega um modelo e coleta suas métricas
    
    Args:
        model_name: Nome do modelo
        embeddings_class: Classe de embeddings (ex: HuggingFaceEmbeddings)
        collector: Instância do ModelMetricsCollector
        **kwargs: Argumentos adicionais para o modelo
    
    Returns:
        tuple: (modelo_carregado, métricas)
    """
    start_time = time.time()
    
    # Carrega o modelo
    model = embeddings_class(model_name=model_name, **kwargs)
    
    load_time = time.time() - start_time
    
    # Detecta dimensão do embedding
    test_embedding = model.embed_query("test")
    embedding_dim = len(test_embedding)
    
    # Coleta métricas
    metrics = collector.collect_metrics(model_name, model, embedding_dim, load_time)
    
    return model, metrics
