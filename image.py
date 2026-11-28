import os
import random
import shutil
from pathlib import Path
from typing import Tuple, List
def count_images_in_folders(dataset_path, extensions=(".jpg", ".jpeg", ".png")):
    """
    Count number of images in each class folder inside a dataset directory.

    Args:
        dataset_path (str): Path to dataset directory.
        extensions (tuple): Allowed image file extensions.

    Returns:
        dict: Folder name as key and image count as value.
    """
    counts = {}
    for folder in os.listdir(dataset_path):
        folder_path = os.path.join(dataset_path, folder)
        if os.path.isdir(folder_path):
            image_count = sum(
                1 for file in os.listdir(folder_path)
                if file.lower().endswith(extensions)
            )
            counts[folder] = image_count
    return counts


# Example usage:
dataset_dir = "C:\\Users\\1040G7\\Documents\\INTERNSHIP\\NITDA\\Data_Science_Advance\\Brain_tumor_project\\test"  # change this to your dataset path
counts = count_images_in_folders(dataset_dir)

print("Image counts per class:")
for folder, count in counts.items():
    print(f"{folder}: {count}")



IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif")

def list_image_files(folder: Path, exts: Tuple[str, ...] = IMAGE_EXTS) -> List[Path]:
    """Return a list of image file Paths in folder (non-recursive)."""
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts]

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def balance_classes_move_to_validation(
    source_dir: str,
    validation_dir: str,
    target_count: int = 224,
    exts: Tuple[str, ...] = IMAGE_EXTS,
    seed: int = 42,
    dry_run: bool = True,
    verbose: bool = True,
):
    """
    For each class folder in source_dir:
      - If number of images > target_count, move random excess images to validation_dir/class_name
      - If number of images <= target_count, do nothing.

    Args:
      source_dir: path to directory that contains class subfolders (e.g., train/)
      validation_dir: path where moved files will be placed, in class subfolders
      target_count: desired max images to remain in each class
      seed: random seed for reproducibility
      dry_run: if True, only print what would be moved (no filesystem changes)
      verbose: print progress
    """
    random.seed(seed)
    src = Path(source_dir)
    val = Path(validation_dir)

    if not src.exists() or not src.is_dir():
        raise ValueError(f"Source directory does not exist or is not a directory: {src}")

    ensure_dir(val)

    class_folders = [p for p in src.iterdir() if p.is_dir()]
    if verbose:
        print(f"Found {len(class_folders)} class folders in '{src}'.")

    summary = {}

    for cls in class_folders:
        images = [p for p in list_image_files(cls, exts)]
        n = len(images)
        summary[cls.name] = {"start_count": n, "moved": 0, "end_count": None}

        if n <= target_count:
            if verbose:
                print(f"[KEEP] {cls.name}: {n} images (<= {target_count}) — no action.")
            summary[cls.name]["end_count"] = n
            continue

        # number to move
        to_move_count = n - target_count
        if verbose:
            print(f"[TRIM] {cls.name}: {n} images -> move {to_move_count} to validation (target {target_count}).")

        # choose random files to move
        chosen = random.sample(images, to_move_count)

        # prepare validation class folder
        dest_cls_folder = val / cls.name
        ensure_dir(dest_cls_folder)

        for file_path in chosen:
            dest_path = dest_cls_folder / file_path.name
            # handle potential name collisions in validation folder
            if dest_path.exists():
                # create a unique name by appending a counter
                stem = file_path.stem
                suffix = file_path.suffix
                i = 1
                while True:
                    alt = dest_cls_folder / f"{stem}_{i}{suffix}"
                    if not alt.exists():
                        dest_path = alt
                        break
                    i += 1

            if dry_run:
                if verbose:
                    print(f"DRY RUN -> WOULD MOVE: {file_path}  -->  {dest_path}")
            else:
                shutil.move(str(file_path), str(dest_path))
                if verbose:
                    print(f"MOVED: {file_path}  -->  {dest_path}")

        summary[cls.name]["moved"] = to_move_count
        summary[cls.name]["end_count"] = n - to_move_count

    if verbose:
        print("\nSummary:")
        for cls_name, info in summary.items():
            print(f" - {cls_name}: start={info['start_count']}, moved={info['moved']}, end={info['end_count']}")

    return summary

if __name__ == "__main__":
    # === CONFIGURE THESE PATHS BEFORE RUNNING ===
    SOURCE_DIR = "C:\\Users\\1040G7\\Downloads\\test\\Testing"   # <-- change this
    VALIDATION_DIR = "C:\\Users\\1040G7\\Documents\\INTERNSHIP\\NITDA\\Data_Science_Advance\\Brain_tumor_project\\test"   # <-- change this
    TARGET_PER_CLASS = 224  # desired number of images to keep in each class folder
    RANDOM_SEED = 120
    DRY_RUN = False   # Set to False when you're ready to actually move files

    # Run
    summary = balance_classes_move_to_validation(
        SOURCE_DIR,
        VALIDATION_DIR,
        target_count=TARGET_PER_CLASS,
        seed=RANDOM_SEED,
        dry_run=DRY_RUN,
        verbose=True,
    )

    # If you ran with DRY_RUN=True and are happy with the output, re-run with DRY_RUN=False.
