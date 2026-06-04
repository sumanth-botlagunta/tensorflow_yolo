"""
Task registration and factory.
"""
from task.yolo import YOLOv8Task

def get_task(params, model, optimizer, loss_fn, global_batch_size):
    """
    Returns the appropriate task instance based on params.
    """
    task_type = params['model']['task_type']
    
    if 'detection' in task_type:
        return YOLOv8Task(params, model, optimizer, loss_fn, global_batch_size)
    
    raise ValueError(f"Unsupported task type: {task_type}")
