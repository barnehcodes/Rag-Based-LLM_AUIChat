from zenml import pipeline, get_step_context
from zenml.client import Client
from data.Data_preprocessing import preprocess_data
from data.index_storage import create_and_store_index
from valisation.validation import validate_qdrant_storage
from workflows.model_saving import save_model_for_deployment
from workflows.model_training import placeholder_model_trainer
from workflows.ui_launcher import launch_ui_components
from workflows.vertex_deployment import deploy_model_to_vertex
from zenml.integrations.seldon.services import (
    SeldonDeploymentConfig,
    SeldonDeploymentService,
)
from zenml.integrations.seldon.steps import seldon_model_deployer_step
import sys
import os

# Define constants for deployment
SELDON_DEPLOYMENT_NAME = "auichat-smollm-deployment"
MLFLOW_MODEL_NAME = "auichat-smollm-360m"

# Activate the GCP stack if running with cloud resources
def activate_gcp_stack():
    """Activates the GCP stack for cloud deployments"""
    try:
        client = Client()
        # Check if gcp-stack exists
        stacks = client.list_stacks()
        if "gcp-stack" in [s.name for s in stacks]:
            client.activate_stack("gcp-stack")
            print("✅ Activated GCP stack for cloud resources")
            return True
        else:
            print("⚠️ GCP stack not found. Using default stack.")
            return False
    except Exception as e:
        print(f"⚠️ Error activating GCP stack: {e}")
        print("⚠️ Continuing with default stack")
        return False

# Define the Seldon deployment pipeline
@pipeline(enable_cache=False)
def auichat_seldon_deployment_pipeline():
    """
    Deployment pipeline for AUIChat that runs preprocessing, indexing,
    validation, saves the model via MLflow, deploys it to Seldon,
    and launches the UI components.
    """
    nodes_file = preprocess_data()
    index_status = create_and_store_index(nodes_file)
    validation_result = validate_qdrant_storage(after=[index_status])

    if not validation_result:
        print("❌ Qdrant storage validation failed. Stopping pipeline.")
        return

    # Save the model using MLflow, returns the URI string
    model_uri = save_model_for_deployment(after=[validation_result])
    
    # Try to deploy with Seldon
    try:
        # Define the Seldon deployment configuration
        deployment_config = SeldonDeploymentConfig(
            model_name=SELDON_DEPLOYMENT_NAME,
            implementation="TRANSFORMER",
            parameters=[],
            resources={
                "requests": {"cpu": "100m", "memory": "512Mi"},
                "limits": {"cpu": "1000m", "memory": "1Gi"}
            },
            replicas=1,
            secret_name="",
        )

        # Deploy the model to Seldon
        deployment_service = seldon_model_deployer_step(
            model=model_uri,
            service_config=deployment_config,
            after=[model_uri]
        )
        print("✅ Model deployed successfully with Seldon Core!")
        
        # Launch UI components after deployment
        launch_ui_components(after=[deployment_service])
    except Exception as e:
        print(f"❌ Seldon deployment failed: {str(e)}")
        print("⚠️ Continuing with UI launch without Seldon deployment.")
        
        # Launch UI components without deployment
        launch_ui_components(after=[model_uri])

# Define the Vertex AI deployment pipeline
@pipeline(enable_cache=False)
def auichat_vertex_deployment_pipeline():
    """
    Deployment pipeline for AUIChat that uses Google Cloud Vertex AI
    for model deployment instead of Seldon Core.
    """
    nodes_file = preprocess_data()
    index_status = create_and_store_index(nodes_file)
    validation_result = validate_qdrant_storage(after=[index_status])

    if not validation_result:
        print("❌ Qdrant storage validation failed. Stopping pipeline.")
        return

    # Save the model using MLflow, returns the URI string
    model_uri = save_model_for_deployment(after=[validation_result])
    
    # Deploy with Vertex AI
    try:
        # Extract the model URI string from StepArtifact
        if hasattr(model_uri, 'read'):
            # This is the proper way to access the content of a StepArtifact
            model_uri_str = model_uri.read()
            print(f"📦 Extracted model URI for deployment: {model_uri_str}")
        elif hasattr(model_uri, 'uri'):
            # Alternative way to access the URI if read() isn't available
            model_uri_str = model_uri.uri
            print(f"📦 Extracted model URI from uri attribute: {model_uri_str}")
        elif isinstance(model_uri, dict) and 'uri' in model_uri:
            # If model_uri is already a dictionary
            model_uri_str = model_uri['uri']
            print(f"📦 Extracted model URI from dictionary: {model_uri_str}")
        elif isinstance(model_uri, str):
            # If model_uri is already a string
            model_uri_str = model_uri
            print(f"📦 Using model URI directly as string: {model_uri_str}")
        else:
            # Convert to string as last resort
            model_uri_str = str(model_uri)
            print(f"⚠️ Using string representation of model_uri: {model_uri_str}")
        
        # Deploy the model to a Vertex AI endpoint with minimal resources
        deployment_info = deploy_model_to_vertex(
            model_uri=model_uri_str,  # Pass the extracted string URI
            machine_type="n1-standard-2",  # Low-cost machine type
            min_replicas=1,
            max_replicas=1,
            after=[model_uri]
        )
        
        # Check if deployment was successful
        if hasattr(deployment_info, 'read'):
            # If deployment_info is a ZenML StepArtifact, try to read its content
            try:
                deployment_data = deployment_info.read()
                print(f"✅ Model deployed successfully on Vertex AI!")
                print(f"   Deployment information available in ZenML dashboard.")
                # Pass the deployment_info to the UI launcher
                launch_ui_components(after=[deployment_info])
            except Exception as e:
                print(f"⚠️ Could not read deployment info: {str(e)}")
                print("⚠️ Continuing with UI launch without model deployment.")
                launch_ui_components(after=[model_uri])
        elif isinstance(deployment_info, dict):
            # If deployment_info is a dictionary
            endpoint_url = deployment_info.get('endpoint_url', 'URL not available')
            if endpoint_url != 'deployment_failed':
                print(f"✅ Model deployed successfully on Vertex AI!")
                print(f"   Endpoint URL: {endpoint_url}")
                # Launch UI components after deployment
                launch_ui_components(after=[deployment_info])
            else:
                error_msg = deployment_info.get('error', 'Unknown error')
                print(f"❌ Vertex AI deployment failed: {error_msg}")
                print("⚠️ Continuing with UI launch without model deployment.")
                # Launch UI components without deployment
                launch_ui_components(after=[model_uri])
        else:
            print(f"⚠️ Unexpected deployment_info type: {type(deployment_info)}.")
            print("⚠️ Continuing with UI launch without model deployment.")
            # Launch UI components without deployment
            launch_ui_components(after=[model_uri])
            
    except Exception as e:
        print(f"❌ Vertex AI deployment failed: {str(e)}")
        print("⚠️ Continuing with UI launch without model deployment.")
        
        # Launch UI components without deployment
        launch_ui_components(after=[model_uri])

# Pipeline that skips the deployment step entirely
@pipeline(enable_cache=False)
def auichat_no_deploy_pipeline():
    """
    Simplified pipeline for AUIChat that runs preprocessing, indexing,
    validation, saves the model via MLflow, and launches the UI components
    without attempting deployment.
    """
    nodes_file = preprocess_data()
    index_status = create_and_store_index(nodes_file)
    validation_result = validate_qdrant_storage(after=[index_status])

    if not validation_result:
        print("❌ Qdrant storage validation failed. Stopping pipeline.")
        return

    # Save the model using MLflow, returns the URI string
    model_uri = save_model_for_deployment(after=[validation_result])
    
    # Launch UI components after model saving
    launch_ui_components(after=[model_uri])


if __name__ == "__main__":
    # Process environment variable for deployment type
    deployment_type = os.environ.get("AUICHAT_DEPLOYMENT", "").lower()
    
    # Process command line arguments
    if len(sys.argv) > 1:
        deployment_type = sys.argv[1].lower()
    
    # Activate appropriate stack based on deployment type
    if deployment_type in ["seldon", "vertex"]:
        activate_gcp_stack()
    
    # Run the appropriate pipeline based on deployment type
    if deployment_type == "seldon":
        print("🚀 Running pipeline with Seldon deployment...")
        auichat_seldon_deployment_pipeline()
    elif deployment_type == "vertex":
        print("🚀 Running pipeline with Vertex AI deployment...")
        auichat_vertex_deployment_pipeline()
    else:
        print("🚀 Running pipeline without deployment step...")
        auichat_no_deploy_pipeline()
