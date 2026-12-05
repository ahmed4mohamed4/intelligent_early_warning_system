from pydantic import BaseModel, ConfigDict


class PatientInput(BaseModel):
    model_config = ConfigDict(extra="allow")


class PredictionResponse(BaseModel):
    predicted_class: int
    predicted_label: str
    deterioration_probability: float
    prediction_horizon_hours: int
    decision_rule: str
