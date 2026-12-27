import os
import torch
import torch.nn as nn
import torch.optim as optim
from LoadDataset import *
from base_model import BaseModel
import torch.nn.functional as F
from WideResnet import WideResNet
from torch.utils.data import DataLoader, random_split
from Resnet import ResNet18, PreActResNet18, ResNet50, ResNet101, ResNet34

def train_base_model(
    model,
    train_dataset=None,
    dtype=torch.float32,
    val_dataset=None,
    class_map=None,
    batch_size: int = 32,
    lr: float = 1e-4,
    n_epochs: int = 50,
    save_epc: int = 5,
    device: str = "cuda",
    scheduler_type: str = None,
    save_dir: str = "./checkpoints",
    start_epoch: int = 0,
    optimizer_state=None,
    # ✅ NEW: allow passing loaders (HF datasets usually work best this way)
    train_loader=None,
    val_loader=None,
    # ✅ NEW: dataloader options (used only if loader not provided)
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
):
    # ---- class map ----
    if isinstance(class_map, dict):
        class2idx = class_map
        idx2class = {v: k for k, v in class_map.items()}
    elif isinstance(class_map, list):
        class2idx = {cls: i for i, cls in enumerate(class_map)}
        idx2class = {i: cls for i, cls in enumerate(class_map)}
    else:
        raise ValueError("class_map must be list or dict")

    # ---- build loaders if not provided ----
    if train_loader is None:
        if train_dataset is None:
            raise ValueError("Either train_loader or train_dataset must be provided.")

    # if val_loader is None and val_dataset is not None:
    #     val_loader = DataLoader(
    #         val_dataset,
    #         batch_size=batch_size,
    #         shuffle=False,
    #         num_workers=num_workers,
    #         pin_memory=pin_memory,
    #         drop_last=False,
    #     )

    if val_loader is not None and val_dataset is not None:
        print(f"Loaded val dataset with {len(val_dataset)} samples.")

    # ---- optimizer / loss ----
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    if optimizer_state:
        optimizer.load_state_dict(optimizer_state)

    if scheduler_type == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    elif scheduler_type == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    else:
        scheduler = None

    model.to(device)
    model.train()
    print(f"Training from epoch {start_epoch}...")

    # ---- helper: parse different batch formats ----
    def unpack_batch(batch):
        """
        Returns: images_tensor, labels_tensor_or_list, idx_tensor_or_None
        Supports:
          - (images, labels)
          - (images, labels, idx)
          - dict: {'pixel_values':..., 'label':..., 'idx':...}
        """
        idx = None

        # tuple/list batch
        if isinstance(batch, (tuple, list)):
            if len(batch) == 2:
                images, labels = batch
            elif len(batch) >= 3:
                images, labels, idx = batch[0], batch[1], batch[2]
            else:
                raise ValueError(f"Unexpected batch length: {len(batch)}")
            return images, labels, idx

        # dict batch (HF datasets)
        if isinstance(batch, dict):
            if "pixel_values" in batch:
                images = batch["pixel_values"]
            elif "image" in batch:
                # If you didn't create pixel_values in transform, you'll get PIL objects
                # This branch is here to fail loudly with a useful message.
                images = batch["image"]
                raise ValueError(
                    "Batch contains 'image' but no 'pixel_values'. "
                    "Please add a torchvision transform in Dataset.with_transform(...) "
                    "to create 'pixel_values' as a torch.Tensor."
                )
            else:
                raise ValueError(f"Unknown image key in batch: {list(batch.keys())}")

            labels = batch.get("label", batch.get("labels", None))
            if labels is None:
                raise ValueError(f"No label found in batch keys: {list(batch.keys())}")

            idx = batch.get("idx", None)
            return images, labels, idx

        raise ValueError(f"Unsupported batch type: {type(batch)}")

    # ---- training loop ----
    for epoch in range(start_epoch, n_epochs):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for step, batch in enumerate(train_loader):
            images, labels, idx = unpack_batch(batch)

            # images
            if not torch.is_tensor(images):
                raise ValueError(
                    f"Images must be a torch.Tensor, got {type(images)}. "
                    "Ensure your dataset transform returns 'pixel_values' tensor."
                )
            images = images.to(device=device, dtype=dtype)
            # labels
            # labels can be list[str], tensor, list[int]
            if isinstance(labels, (list, tuple)) and len(labels) > 0 and isinstance(labels[0], str):
                y_true = torch.tensor([class2idx[cls] for cls in labels], dtype=torch.long, device=device)
            else:
                # HF returns torch.Tensor already, or list[int]
                y_true = torch.as_tensor(labels, dtype=torch.long, device=device)
            
            optimizer.zero_grad()
            logits = model(images).float()
            loss = criterion(logits, y_true)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            preds = torch.argmax(logits, dim=1)

            correct += (preds == y_true).sum().item()
            total += y_true.size(0)

            if (step + 1) % 10 == 0:
                # print(f"y true is {y_true} and pred is {preds}!!!")
                print(
                    f"[Epoch {epoch + 1}/{n_epochs}] Step {step + 1}/{len(train_loader)} "
                    f"Loss: {loss.item():.4f}"
                )

        if scheduler is not None:
            scheduler.step()

        train_acc = correct / max(total, 1)
        avg_loss = running_loss / max(len(train_loader), 1)
        print(
            f"[Epoch {epoch + 1}/{n_epochs}] Train Loss: {avg_loss:.4f}, "
            f"Train Acc: {train_acc * 100:.2f}%, "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

        # ---- validation (optional) ----
        if val_loader is not None:
            model.eval()
            v_correct, v_total = 0, 0
            v_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    images, labels, idx = unpack_batch(batch)
                    images = images.to(device=device, dtype=dtype)

                    if isinstance(labels, (list, tuple)) and len(labels) > 0 and isinstance(labels[0], str):
                        y_true = torch.tensor([class2idx[cls] for cls in labels], dtype=torch.long, device=device)
                    else:
                        y_true = torch.as_tensor(labels, dtype=torch.long, device=device)

                    logits = model(images).float()
                    loss = criterion(logits, y_true)
                    v_loss += loss.item()

                    preds = torch.argmax(logits, dim=1)
                    v_correct += (preds == y_true).sum().item()
                    v_total += y_true.size(0)

            val_acc = v_correct / max(v_total, 1)
            val_loss = v_loss / max(len(val_loader), 1)
            print(f"[Epoch {epoch + 1}/{n_epochs}] Val Loss: {val_loss:.4f}, Val Acc: {val_acc * 100:.2f}%")

        # ---- checkpoint ----
        if (epoch + 1) % save_epc == 0:
            os.makedirs(save_dir, exist_ok=True)
            ckpt_path = os.path.join(save_dir, f"Base_Model_Epoch{epoch + 1}.pt")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "batch_size": batch_size,
                    "model_state": model.state_dict(),
                },
                ckpt_path,
            )
            print(f"Checkpoint saved: {ckpt_path}")
# def train_base_model(
#         model: BaseModel,
#         train_dataset,
#         dtype=torch.float32,
#         val_dataset=None,
#         class_map=None,
#         batch_size: int = 32,
#         lr: float = 1e-4,
#         n_epochs: int = 50,
#         save_epc: int = 5,
#         device: str = "cuda",
#         scheduler_type: str = None,
#         save_dir: str = "./checkpoints",
#         start_epoch: int = 0,
#         optimizer_state: str = None
# ):
#     # --- 构建 class2idx ---
#     if isinstance(class_map, dict):
#         class2idx = class_map
#         idx2class = {v: k for k, v in class_map.items()}
#     elif isinstance(class_map, list):
#         class2idx = {cls: i for i, cls in enumerate(class_map)}
#         idx2class = {i: cls for i, cls in enumerate(class_map)}
#     else:
#         raise ValueError("class_map must be list or dict")

#     train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
#     print(f"Loaded vali dataset with {len(val_dataset)} images.")
#     val_loader = DataLoader(val_dataset, batch_size=32, shuffle=True) if val_dataset else None

#     #optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
#     optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
#     criterion = nn.CrossEntropyLoss()
#     if optimizer_state:
#         optimizer.load_state_dict(optimizer_state)
#         # scheduler
#     if scheduler_type == "step":
#         scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
#     elif scheduler_type == "cosine":
#         scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
#     else:
#         scheduler = None

#     # model.to(device, dtype=dtype)
#     model.train()
#     print(f"Training from {start_epoch}...")
#     for epoch in range(start_epoch, n_epochs):
#         running_loss = 0.0
#         correct, total = 0, 0
#         for batch_idx, (images, labels) in enumerate(train_loader):
#             images = images.to(device, dtype=dtype)
            
#             # --- labels: classname -> index ---
#             if isinstance(labels[0], str):
#                 y_true = torch.tensor([class2idx[cls] for cls in labels], dtype=torch.long, device=device)
#             else:
#                 y_true = labels.to(device, dtype=torch.long)
            
#             optimizer.zero_grad()
#             logits = model(images).float()
#             # logits = logits / logits.norm(dim=-1, keepdim=True)
#             preds = torch.argmax(logits, dim=1)
#             loss = criterion(logits, y_true)
#             loss.backward()
#             optimizer.step()
#             running_loss += loss.item()
#             if (batch_idx + 1) % 10 == 0:
#                 print(f"[Epoch {epoch + 1}/{n_epochs}] Step {batch_idx + 1}/{len(train_loader)}, "
#                       f"Loss: {loss.item():.4f}")
                                
#             if isinstance(labels[0], str):
#                 y_true = torch.tensor([class2idx[cls] for cls in labels], dtype=torch.long, device=device)
#             else:
#                 y_true = labels.to(device, dtype=torch.long)

#             correct += (preds == y_true).sum().item()
#             total += y_true.size(0)
#         if scheduler is not None:
#             scheduler.step()
#         acc = correct / total
#         print(f"Validation Accuracy: {acc * 100:.2f}%")
#         avg_loss = running_loss / len(train_loader)
#         print(f"[Epoch {epoch}/{n_epochs}] Average Loss: {avg_loss:.4f}, "
#               f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
#         if (epoch + 1) % save_epc == 0:
#             os.makedirs(save_dir, exist_ok=True)
#             ckpt_path = os.path.join(save_dir, f"Base_Model_Epoch{epoch + 1}.pt")
#             torch.save({
#                 "epoch": epoch + 1,
#                 "batch_size": batch_size,
#                 "model_state": model.state_dict(),
#                 "optimizer_state": optimizer.state_dict()
#             }, ckpt_path)
#             print(f"Checkpoint saved: {ckpt_path}")

def train_bm_main(args):
    """
    Train base model with either:
      A) HuggingFace Dataset / DataLoader passed via args["train_dataset"] / args["train_loader"]
      B) Legacy local ImageFolder-style dataset via Office31Dataset(args["train_img_dir"])

    Expected args keys (minimal):
      - save_dir, device, dtype, batchsize, epochs, lr, lr_type, n_epc_save
      - model_arch, depth
      - resume (bool), ckpt_dir
      - size (image size for legacy dataset)
      - OPTIONAL: train_dataset, train_loader, val_dataset, val_loader
      - OPTIONAL: num_workers, pin_memory, drop_last, split_ratio (default 0.9)
      - OPTIONAL: train_sorts (or "train sorts")
    """

    # ===== basic =====
    os.makedirs(args["save_dir"], exist_ok=True)
    print("Starting Base Model Training...")

    device = args["device"]
    dtype = args["dtype"]
    save_dir = args["save_dir"]
    bs = args["batchsize"]
    epochs = args["epochs"]
    lr = args["lr"]
    scheduler_type = args.get("lr_type", None)
    save_epc = args.get("n_epc_save", 1)
    arch = args.get("model_arch", "resnet101")
    depth = args.get("depth", 52)

    resume = args.get("resume", False)
    ckpt_dir = args.get("ckpt_dir", None)

    drop_last = args.get("drop_last", False)
    split_ratio = args.get("split_ratio", 0.9)

    train_tag = args.get("train_sorts", args.get("train sorts", "unknown"))
    print(f"Dataset tag: {train_tag}")

    # ===== 1) Load dataset / loader (prefer external) =====
    train_loader = args.get("train_loader", None)
    val_loader = args.get("val_loader", None)
    train_dataset = args.get("train_dataset", None)
    val_dataset = args.get("val_dataset", None)

    if train_dataset is None:
        # Legacy fallback: local folder dataset
        if args.get("train_img_dir", None) is None:
            raise ValueError("Either args['train_dataset'] or args['train_img_dir'] must be provided.")
        train_dataset = Office31Dataset(args["train_img_dir"], size=args.get("size", 224), preprocess=None)

    # ===== 2) Determine num_classes + class2idx =====
    if hasattr(train_dataset, "classes"):
        # ImageFolder-like
        num_classes = len(train_dataset.classes)
        class2idx = {cls: i for i, cls in enumerate(train_dataset.classes)}
    else:
        # HuggingFace Dataset: label feature provides num_classes
        if not hasattr(train_dataset, "features") or "label" not in train_dataset.features:
            raise ValueError("HF dataset must have features['label'].")
        label_feat = train_dataset.features["label"]
        if not hasattr(label_feat, "num_classes") or label_feat.num_classes is None:
            raise ValueError("HF label feature must have num_classes (ClassLabel).")
        num_classes = label_feat.num_classes
        # training loop likely only needs mapping for logging; keep simple
        class2idx = {str(i): i for i in range(num_classes)}

    # ===== 3) Build / Split datasets if val not provided =====
    if val_dataset is None and val_loader is None:
        # Simple 90/10 split
        n = len(train_dataset)
        n_train = int(split_ratio * n)
        n_val = n - n_train
        train_dataset, val_dataset = random_split(train_dataset, [n_train, n_val])
        print(f"Train size: {len(train_dataset)}, Validation size: {len(val_dataset)}")

    # ===== 4) Build DataLoaders if not provided =====
    if train_loader is None:
        train_loader = DataLoader(
            train_dataset,
            batch_size=bs,
            shuffle=True,
            drop_last=drop_last,
        )
    if val_loader is None:
        # val_dataset might still be None (if user explicitly passes val_loader)
        if val_dataset is not None:
            val_loader = DataLoader(
                val_dataset,
                batch_size=bs,
                shuffle=False,
                drop_last=False,
            )

    # ===== 5) Build model (and optionally resume) =====
    def build_model(num_classes_):
        a = arch.lower()
        if a == "resnet18":
            backbone = ResNet18(n_cls=num_classes_)
            return BaseModel(backbone, arch_name="resnet").to(device)
        if a == "resnet34":
            backbone = ResNet34(n_cls=num_classes_)
            return BaseModel(backbone, arch_name="resnet").to(device)
        if a == "resnet50":
            backbone = ResNet50(n_cls=num_classes_)
            return BaseModel(backbone, arch_name="resnet").to(device)
        if a == "resnet101":
            backbone = ResNet101(n_cls=num_classes_)
            return BaseModel(backbone, arch_name="resnet").to(device)
        if a == "wideresnet":
            backbone = WideResNet(depth=depth, widen_factor=10, num_classes=num_classes_)
            return BaseModel(backbone, arch_name="WideResNet").to(device)
        raise ValueError(f"Unsupported architecture name: {arch}")

    start_epoch = 0
    optimizer_state = None
    model = None

    if resume:
        if ckpt_dir is None or not os.path.isdir(ckpt_dir):
            print("Resume=True but ckpt_dir not found. Training from scratch.")
            model = build_model(num_classes)
        else:
            ckpts = [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
            if not ckpts:
                print("No checkpoint found. Training from scratch.")
                model = build_model(num_classes)
            else:
                # sort by EpochXX.pt pattern
                def _ep(x):
                    try:
                        return int(x.split("Epoch")[-1].split(".pt")[0])
                    except Exception:
                        return -1

                ckpts = sorted(ckpts, key=_ep)
                latest = ckpts[-1]
                latest_path = os.path.join(ckpt_dir, latest)
                latest_epoch = _ep(latest)
                print(f"Latest checkpoint: {latest_path} (epoch={latest_epoch})")

                ckpt = torch.load(latest_path, map_location=device)
                optimizer_state = ckpt.get("optimizer_state", None)
                bs = ckpt.get("batch_size", bs)
                start_epoch = latest_epoch + 1

                model = build_model(num_classes)
                if "model_state" in ckpt:
                    model.load_state_dict(ckpt["model_state"])
                    print("Loaded model_state successfully.")
                else:
                    print("Warning: 'model_state' not found in checkpoint; continuing with fresh weights.")

                print(f"Resume: batch_size={bs}, start_epoch={start_epoch}")
    else:
        print(f"🚀 Training from scratch. bs={bs}, lr={lr}, epochs={epochs}")
        model = build_model(num_classes)

    # ===== 6) Call training loop =====
    # If your train_base_model currently expects datasets (not loaders),
    # you can pass both and update it to prefer loaders if provided.
    train_base_model(
        model=model,
        train_dataset=train_dataset,        # keep for compatibility
        val_dataset=val_dataset,            # keep for compatibility
        train_loader=train_loader,          # NEW: update train_base_model to use if not None
        val_loader=val_loader,              # NEW
        class_map=class2idx,
        dtype=dtype,
        n_epochs=epochs,
        batch_size=bs,
        lr=lr,
        scheduler_type=scheduler_type,
        save_dir=save_dir,
        save_epc=save_epc,
        start_epoch=start_epoch,
        optimizer_state=optimizer_state,
    )
# def train_bm_main(args):
#     global model
#     os.makedirs(args["save_dir"], exist_ok=True)
#     print("Starting Base Model Training...")
#     device = args['device']
#     dtype = args['dtype']
#     save_dirs, bs, epochs, lr = args['save_dir'], args['batchsize'], args['epochs'], args['lr']
#     lr_scheduler, save_epc = args['lr_type'], args['n_epc_save']
#     archive_name, depth = args['model_arch'], args['depth']
#     ckpt_paths = args['ckpt_dir']
    
#     # --- Load DSLR test dataset ---
#     dataset = Office31Dataset(args['train_img_dir'], size=args['size'], preprocess=None)
#     print(f"Dataset is {args['train sorts']}!!!")
#     # --- resume checkpoint ---
#     start_epoch = 0
#     optimizer_state = None
#     if args['resume']:
#         ckpts = [f for f in os.listdir(ckpt_paths) if f.endswith(".pt")]
#         if ckpts:
#             # 按 epoch 排序
#             ckpts = sorted(ckpts, key=lambda x: int(x.split("Epoch")[-1].split(".pt")[0]))
#             latest_ckpt = os.path.join(ckpt_paths, ckpts[-1])
#             latest_epoch = int(ckpts[-1].split("Epoch")[-1].split(".pt")[0])
#             print("Latest checkpoint:", latest_ckpt, "epoch:", latest_epoch)

#             ckpt = torch.load(latest_ckpt, map_location=device)
#             optimizer_state = ckpt.get("optimizer_state", None)
#             bs = ckpt.get("batch_size", bs)
#             # start_epoch = ckpt.get("epoch", 0)
#             start_epoch = latest_epoch + 1
#             # --- Load Base Model ---
#             num_classes=len(dataset.classes)
#             # backbone = WideResNet(depth=depth, num_classes=len(dataset.classes))
#             if archive_name.lower() == 'resnet18':
#                 backbone = ResNet18(n_cls=num_classes)
#                 model = BaseModel(backbone, arch_name='resnet').to(device)
                
#             elif archive_name.lower() == 'resnet34':
#                 backbone = ResNet34(n_cls=num_classes)
#                 model = BaseModel(backbone, arch_name='resnet').to(device)
                
#             elif archive_name.lower() == 'resnet50':
#                 backbone = ResNet50(n_cls=num_classes)
#                 model = BaseModel(backbone, arch_name='resnet').to(device)
                
#             elif archive_name.lower() == 'resnet101':
#                 backbone = ResNet101(n_cls=num_classes)
#                 model = BaseModel(backbone, arch_name='resnet').to(device)
#             elif archive_name.lower() == 'wideresnet':
#                 backbone = WideResNet(depth=depth, widen_factor=10, num_classes=num_classes)
#                 model = BaseModel(backbone, arch_name='WideResNet').to(device)

#             else:
#                 raise ValueError(f"Unsupported architecture name: {archive_name}")
#             if latest_epoch is None:
#                 raise ValueError("Must provide 'ckpt_path' when load=True")

#             else:
#                 ckpt = torch.load(latest_ckpt, map_location=device)
#                 print(f"Loaded checkpoint from {latest_ckpt}, epoch={ckpt.get('epoch', 'unknown')}")

#             # load previous ckpt
#             if "model_state" in ckpt:
#                 model.load_state_dict(ckpt["model_state"])
#                 print("Loaded successfully!!")

#             print(f"Loaded base model batch_size={bs}, resume from epoch {start_epoch}")
#         else:
#             print("No checkpoint found, training from scratch.")

#     else:
#         print(f"🚀 Training from scratch.Batchsize is {bs}, lr is {lr}, start from {start_epoch} and end for {epochs}")
#         # backbone = WideResNet(depth=depth, num_classes=len(dataset.classes))
#         num_classes = len(dataset.classes)
#         # backbone = WideResNet(depth=depth, num_classes=len(dataset.classes))
#         if archive_name.lower() == 'resnet18':
#             backbone = ResNet18(n_cls=num_classes)
#             model = BaseModel(backbone, arch_name='resnet').to(device)
#             print(f'{archive_name} loaded successfully !!!!' )
#         elif archive_name.lower() == 'resnet34':
#             backbone = ResNet34(n_cls=num_classes)
#             model = BaseModel(backbone, arch_name='resnet').to(device)
#             print(f'{archive_name} loaded successfully !!!!' )
#         elif archive_name.lower() == 'resnet50':
#             backbone = ResNet50(n_cls=num_classes)
#             model = BaseModel(backbone, arch_name='resnet').to(device)
#             print(f'{archive_name} loaded successfully !!!!' )
#         elif archive_name.lower() == 'resnet101':
#             backbone = ResNet101(n_cls=num_classes)
#             model = BaseModel(backbone, arch_name='resnet').to(device)
#             print(f'{archive_name} loaded successfully !!!!' )
#         elif archive_name.lower() == 'wideresnet':
#             backbone = WideResNet(depth=depth, widen_factor=10, num_classes=num_classes)
#             model = BaseModel(backbone, arch_name='WideResNet').to(device)
#             print(f'{archive_name} loaded successfully !!!!' )
#         else:
#             raise ValueError(f"Unsupported architecture name: {archive_name}")
#     class2idx = {cls: i for i, cls in enumerate(dataset.classes)}
#     # vali_dataset = Office31Dataset(args['vali_img_dir'], preprocess=clip_preprocess)
#     # indices = args['subset'] if args['subset'] else None
#     # train_dataset = torch.utils.data.Subset(dataset, indices) if indices else dataset
#     train_dataset = dataset
#     from torch.utils.data import random_split
#     train_size = int(0.9 * len(train_dataset))
#     val_size = len(train_dataset) - train_size
#     train_dataset, vali_dataset = random_split(train_dataset, [train_size, val_size])
#     print(f"Train size: {len(train_dataset)}, Validation size: {len(vali_dataset)}")

#     # vali_dataset = torch.utils.data.Subset(vali_dataset, indices) if indices else vali_dataset
#     train_base_model(
#         model=model,
#         train_dataset=train_dataset,
#         class_map=class2idx,
#         dtype=dtype,
#         val_dataset=vali_dataset,
#         n_epochs=epochs,
#         batch_size=bs,
#         lr=lr,
#         scheduler_type=lr_scheduler,
#         save_dir=save_dirs,
#         save_epc=save_epc,
#         start_epoch=start_epoch,
#         optimizer_state=optimizer_state)







