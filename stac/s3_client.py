from __future__ import annotations

import os
from dataclasses import dataclass

import boto3
from botocore.client import Config
from dotenv import load_dotenv


@dataclass(frozen=True)
class CdseS3Config:
    endpoint_url: str
    access_key: str
    secret_key: str
    region_name: str
    bucket_name: str


def load_cdse_s3_config() -> CdseS3Config:
    """
    Load CDSE S3 configuration from environment variables or .env.
    """
    load_dotenv()

    endpoint_url = os.getenv("CDSE_S3_ENDPOINT_URL")
    access_key = os.getenv("CDSE_S3_ACCESS_KEY")
    secret_key = os.getenv("CDSE_S3_SECRET_KEY")
    region_name = os.getenv("CDSE_S3_REGION", "default")
    bucket_name = os.getenv("CDSE_S3_BUCKET", "eodata")

    missing = [
        name
        for name, value in {
            "CDSE_S3_ENDPOINT_URL": endpoint_url,
            "CDSE_S3_ACCESS_KEY": access_key,
            "CDSE_S3_SECRET_KEY": secret_key,
            "CDSE_S3_BUCKET": bucket_name,
        }.items()
        if not value
    ]

    if missing:
        raise RuntimeError(
            "Missing CDSE S3 configuration: "
            + ", ".join(missing)
            + ". Add them to .env or environment variables."
        )

    return CdseS3Config(
        endpoint_url=endpoint_url,
        access_key=access_key,
        secret_key=secret_key,
        region_name=region_name,
        bucket_name=bucket_name,
    )


def create_cdse_s3_client():
    """
    Create an S3-compatible boto3 client for CDSE.
    """
    config = load_cdse_s3_config()

    return boto3.client(
        "s3",
        endpoint_url=config.endpoint_url,
        aws_access_key_id=config.access_key,
        aws_secret_access_key=config.secret_key,
        region_name=config.region_name,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
        ),
    )


def get_cdse_bucket_name() -> str:
    return load_cdse_s3_config().bucket_name