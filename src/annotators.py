import os
import re
import glob
from typing import Dict, Iterable, List, Optional
import pandas as pd

from omegaconf import DictConfig

from src import label_studio as ls_mod
from src import sagemaker_gt as sm_mod

from deepforest.utilities import read_file as df_read_file

def _download_stamp(csv_file: str) -> str:
    """Sortable download time from a Label Studio CSV name (20260903_120646.csv, train_20250301_101500.csv)."""
    return "_".join(re.findall(r"\d{6,8}", os.path.basename(csv_file)))


def read_label_studio_csvs(csv_files: list[str]) -> pd.DataFrame:
    """Read Label Studio annotation CSVs into the labels the annotators actually gave.

    - Each download is the complete state of a task, so a frame's newest download replaces
      its earlier rows. Unioning them keeps a relabelled box under both labels and
      resurrects boxes the annotator deleted.
    - A box the annotator rejected (rectangle label FalsePositive) is FalsePositive, whatever
      the per-region species dropdown still says. Downloads made before the parser handled
      this carry two rows for such a box at identical coordinates -- FalsePositive and the
      model's prefilled species -- and the species row would otherwise survive as a human
      label.
    """
    if not csv_files:
        return pd.DataFrame()
    df = pd.concat(
        [pd.read_csv(f).assign(_downloaded=_download_stamp(f)) for f in csv_files], ignore_index=True
    )
    df = df[df["_downloaded"] == df.groupby("image_path")["_downloaded"].transform("max")]
    box = ["image_path", "xmin", "ymin", "xmax", "ymax"]
    rejected = df.groupby(box)["label"].transform(lambda s: (s == "FalsePositive").any())
    df["label"] = df["label"].where(~rejected, "FalsePositive")
    return df.drop(columns="_downloaded").drop_duplicates().reset_index(drop=True)


def gather_data(annotation_dir: str, image_dir: str) -> Optional[pd.DataFrame]:
    """
    Unified function to gather annotations from both SageMaker and LabelStudio sources.
    
    Checks for:
    - SageMaker annotation files (*_annotation.csv)
    - LabelStudio annotation files (.csv)
    
    Aggregates data from both sources if present and returns a single DataFrame.
    
    Args:
        annotation_dir: Flight-specific directory containing annotation files
                       (e.g., /path/to/annotations/train/JPG_20241220_145900)
        image_dir: Directory containing images
        
    Returns:
        DataFrame with columns: image_path, xmin, ymin, xmax, ymax, label
        Returns None if no annotation files are found
    """
    parts: List[pd.DataFrame] = []
    
    # Check for SageMaker files (only in the flight-specific directory, not recursive)
    sagemaker_files = sorted(glob.glob(os.path.join(annotation_dir, "*_annotation.csv")))
    
    # Check for LabelStudio files (exclude SageMaker *_annotation.csv)
    all_csv = glob.glob(os.path.join(annotation_dir, "*.csv"))
    labelstudio_files = [f for f in all_csv if not os.path.basename(f).endswith("_annotation.csv")]
    
    # Gather from SageMaker if files are present
    if sagemaker_files:
        sagemaker_df = sm_mod.gather_data(annotation_dir=annotation_dir, image_dir=image_dir)
        if sagemaker_df is not None:
            parts.append(sagemaker_df)
    
    # Gather from LabelStudio if files are present
    if labelstudio_files:
        labelstudio_df = read_label_studio_csvs(labelstudio_files)
        if not labelstudio_df.empty:
            labelstudio_df = df_read_file(labelstudio_df, image_dir)
            if labelstudio_df is not None and not labelstudio_df.empty:
                parts.append(labelstudio_df)
    
    # Return None if no data found
    if not parts:
        return None
    
    # Concatenate all parts
    df = pd.concat(parts, ignore_index=True)
    
    # Remove duplicates and invalid boxes
    df = df.drop_duplicates().reset_index(drop=True)
    df = df[(df["xmax"] > df["xmin"]) & (df["ymax"] > df["ymin"])].copy()
    
    return df


class BaseAnnotator:
    def upload(
        self,
        images: List[str],
        instance_name: str,
        preannotations: Optional[Dict[str, pd.DataFrame]] = None,
        species_to_genus: Optional[Dict[str, str]] = None,
    ) -> None:
        raise NotImplementedError

    def check_for_new_annotations(self, instance_name: str, image_dir: str) -> Optional[pd.DataFrame]:
        raise NotImplementedError

    def gather_data(self, instance_name: str, image_dir: str) -> Optional[pd.DataFrame]:
        raise NotImplementedError


def _sftp_client_kwargs(server_cfg) -> dict:
    """Extract only user, host, key_filename for create_sftp_client (server may have bulk_* paths)."""
    return {k: server_cfg[k] for k in ("user", "host", "key_filename") if k in server_cfg}


class LabelStudioAnnotator(BaseAnnotator):
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.sftp_client = ls_mod.create_sftp_client(**_sftp_client_kwargs(self.cfg.server))
        # Prepare per-flight directories for LS
        flight_name = os.path.basename(self.cfg.image_dir)
        self.cfg.annotation.label_studio.instances.train.csv_dir = os.path.join(self.cfg.annotation.label_studio.instances.train.csv_dir, flight_name)
        self.cfg.annotation.label_studio.instances.validation.csv_dir = os.path.join(self.cfg.annotation.label_studio.instances.validation.csv_dir, flight_name)
        self.cfg.annotation.label_studio.instances.review.csv_dir = os.path.join(self.cfg.annotation.label_studio.instances.review.csv_dir, flight_name)
        os.makedirs(self.cfg.annotation.label_studio.instances.train.csv_dir, exist_ok=True)
        os.makedirs(self.cfg.annotation.label_studio.instances.validation.csv_dir, exist_ok=True)
        os.makedirs(self.cfg.annotation.label_studio.instances.review.csv_dir, exist_ok=True)

    def upload(
        self,
        images: List[str],
        instance_name: str,
        preannotations: Optional[Dict[str, pd.DataFrame]] = None,
        species_to_genus: Optional[Dict[str, str]] = None,
    ) -> None:
        project_name = self.cfg.annotation.label_studio.instances[instance_name].project_name
        ls_mod.upload_to_label_studio(
            images=images,
            sftp_client=self.sftp_client,
            url=self.cfg.annotation.label_studio.url,
            project_name=project_name,
            images_to_annotate_dir=self.cfg.image_dir,
            folder_name=self.cfg.annotation.label_studio.folder_name,
            preannotations=preannotations,
            species_to_genus=species_to_genus,
            metadata_dir=self.cfg.report.metadata_dir,
            annotations_dir=os.path.join(self.cfg.project.root, "annotations"),
            quick_species=self.cfg.annotation.label_studio.quick_species,
        )

    def check_for_new_annotations(self, instance_name: str, image_dir: str) -> Optional[pd.DataFrame]:
        instance_cfg = self.cfg.annotation.label_studio.instances[instance_name]
        return ls_mod.check_for_new_annotations(
            url=self.cfg.annotation.label_studio.url,
            # Strip the flight suffix added in __init__; download_completed_tasks re-appends
            # the flight_name carried on each task, which need not match cfg.image_dir.
            csv_dir=os.path.dirname(instance_cfg.csv_dir),
            project_name=instance_cfg.project_name,
            image_dir=image_dir,
        )

    def gather_data(self, instance_name: str, image_dir: str) -> Optional[pd.DataFrame]:
        instance_csv = self.cfg.annotation.label_studio.instances[instance_name].csv_dir
        return gather_data(annotation_dir=instance_csv, image_dir=image_dir)


class SageMakerAnnotator(BaseAnnotator):
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        # Prepare per-flight directories for SageMaker (similar to LabelStudio)
        self.flight_name = os.path.basename(self.cfg.image_dir)
        self.cfg.annotation.sagemaker.instances.train.csv_dir = os.path.join(self.cfg.annotation.sagemaker.instances.train.csv_dir, self.flight_name)
        self.cfg.annotation.sagemaker.instances.validation.csv_dir = os.path.join(self.cfg.annotation.sagemaker.instances.validation.csv_dir, self.flight_name)
        self.cfg.annotation.sagemaker.instances.review.csv_dir = os.path.join(self.cfg.annotation.sagemaker.instances.review.csv_dir, self.flight_name)
        os.makedirs(self.cfg.annotation.sagemaker.instances.train.csv_dir, exist_ok=True)
        os.makedirs(self.cfg.annotation.sagemaker.instances.validation.csv_dir, exist_ok=True)
        os.makedirs(self.cfg.annotation.sagemaker.instances.review.csv_dir, exist_ok=True)

    def upload(
        self,
        images: List[str],
        instance_name: str,
        preannotations: Optional[Dict[str, pd.DataFrame]] = None,
        species_to_genus: Optional[Dict[str, str]] = None,
    ) -> None:
        # Build S3 URIs
        s3_prefix = getattr(self.cfg.annotation.sagemaker, "s3_prefix", "").rstrip("/")
        if not s3_prefix:
            raise ValueError("config.sagemaker.s3_prefix must be set for SageMaker uploads")

        basenames = [os.path.basename(p) for p in images]
        s3_uris = [os.path.join(s3_prefix, b) for b in basenames]

        out_dir = getattr(self.cfg.annotation.sagemaker, "output_dir", "outputs")
        os.makedirs(out_dir, exist_ok=True)
        jobs_per_day = int(getattr(self.cfg.annotation.sagemaker, "jobs_per_day", 200))

        roster_path = sm_mod.write_daily_roster(s3_uris=s3_uris, output_dir=out_dir, flight_name=self.flight_name)
        jobs_path, selected_uris = sm_mod.assign_jobs_from_roster(
            roster_path=roster_path, output_dir=out_dir, num_jobs=jobs_per_day, flight_name=self.flight_name
        )
        metadata_path = sm_mod.write_daily_metadata(selected_uris, output_dir=out_dir, flight_name=self.flight_name)
        
        # Process preannotations if provided
        preannotations_df = None
        if preannotations is not None and len(preannotations) > 0:
            # Extract basenames from selected S3 URIs
            selected_basenames = {os.path.basename(uri) for uri in selected_uris}
            
            # Collect DataFrames for selected images
            # Note: preannotations dict keys are image_path values (basenames) from the pipeline
            selected_preannotations = []
            for basename in selected_basenames:
                if basename in preannotations:
                    df = preannotations[basename].copy()
                    # Ensure image_path uses basename (matching S3 URI basename)
                    df["image_path"] = basename
                    selected_preannotations.append(df)
            
            # Concatenate all selected preannotations
            if selected_preannotations:
                preannotations_df = pd.concat(selected_preannotations, ignore_index=True)
        
        csv_path = sm_mod.write_daily_annotation_csv(
            selected_uris,
            output_dir=out_dir,
            flight_path=self.flight_name,
            instance_type=instance_name,
            preannotations=preannotations_df,
            flight_name=self.flight_name,
        )

        # Files saved to outputs directory for manual Globus upload
        print(f"Files saved to {out_dir} for manual Globus upload:")
        print(f"  - Roster: {roster_path}")
        print(f"  - Jobs: {jobs_path}")
        print(f"  - Metadata: {metadata_path}")
        print(f"  - CSV: {csv_path}")
        
        # Optional Globus upload (commented out - upload manually via browser)
        # dest_dir = str(getattr(self.cfg.annotation.sagemaker.globus, "dest_dir", "/daily"))
        # client_id = getattr(self.cfg.annotation.sagemaker.globus, "native_app_client_id", None)
        # source_collection_id = getattr(self.cfg.annotation.sagemaker.globus, "source_collection_id", None)
        # dest_collection_id = getattr(self.cfg.annotation.sagemaker.globus, "dest_collection_id", None)
        # refresh_token = getattr(self.cfg.annotation.sagemaker.globus, "refresh_token", None)
        # sm_mod.globus_upload_files(
        #     local_paths=[roster_path, jobs_path, metadata_path, csv_path],
        #     dest_collection_id=dest_collection_id,
        #     dest_dir=dest_dir,
        #     source_collection_id=source_collection_id,
        #     client_id=client_id,
        #     refresh_token=refresh_token,
        # )

    def check_for_new_annotations(self, instance_name: str, image_dir: str) -> Optional[pd.DataFrame]:
        instance_dir = self.cfg.annotation.sagemaker.instances[instance_name].csv_dir
        return gather_data(annotation_dir=instance_dir, image_dir=image_dir)

    def gather_data(self, instance_name: str, image_dir: str) -> Optional[pd.DataFrame]:
        instance_dir = self.cfg.annotation.sagemaker.instances[instance_name].csv_dir
        return gather_data(annotation_dir=instance_dir, image_dir=image_dir)


def get_annotator(cfg: DictConfig) -> BaseAnnotator:
    tool = getattr(cfg.annotation, "annotation_tool", "label_studio")
    if tool == "label_studio":
        return LabelStudioAnnotator(cfg)
    if tool == "sagemaker":
        return SageMakerAnnotator(cfg)
    raise ValueError(f"Unknown annotation tool: {tool}")


