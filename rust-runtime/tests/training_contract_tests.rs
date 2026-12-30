//! Raw training boundary regressions; these do not enable Python fit parity.

use pymars_runtime::{fit_least_squares, fit_model, predict, validate_model_spec};
use pymars_runtime::{TrainingParams, TrainingRequest};

#[test]
fn constant_fit_preserves_all_named_and_unnamed_input_features() {
    for names in [
        None,
        Some(vec![]),
        Some(vec!["x".to_string(), "z".to_string()]),
    ] {
        let request = TrainingRequest {
            x: vec![vec![0.0, 1.0], vec![1.0, 2.0], vec![2.0, 3.0]],
            y: vec![3.0; 3],
            sample_weight: None,
            params: TrainingParams {
                max_terms: 1,
                feature_names: names.clone(),
                ..TrainingParams::default()
            },
        };
        let spec = fit_model(&request).expect("constant fit should succeed");
        assert_eq!(spec.feature_schema.n_features, Some(2));
        assert_eq!(spec.feature_schema.feature_names, names.unwrap_or_default());
        validate_model_spec(&spec).expect("a successful fit must be replayable");
        assert_eq!(predict(&spec, &request.x).unwrap(), request.y);
    }
}

#[test]
fn fit_preserves_an_unused_trailing_feature() {
    let request = TrainingRequest {
        x: (0..20).map(|i| vec![i as f64, (i % 3) as f64]).collect(),
        y: (0..20).map(|i| 1.0 + 2.0 * i as f64).collect(),
        sample_weight: None,
        params: TrainingParams {
            max_terms: 2,
            endspan: 1000.0,
            feature_names: Some(vec!["x".to_string(), "unused".to_string()]),
            ..TrainingParams::default()
        },
    };
    let spec = fit_model(&request).expect("affine fit should succeed");
    assert_eq!(spec.feature_schema.n_features, Some(2));
    validate_model_spec(&spec).expect("a successful fit must be replayable");
    for (actual, expected) in predict(&spec, &request.x).unwrap().iter().zip(&request.y) {
        assert!((actual - expected).abs() < 1e-10);
    }
}

#[test]
fn fit_refuses_inconsistent_input_feature_names() {
    let request = TrainingRequest {
        x: vec![vec![0.0], vec![1.0], vec![2.0]],
        y: vec![1.0, 3.0, 5.0],
        sample_weight: None,
        params: TrainingParams {
            feature_names: Some(vec!["x".to_string(), "extra".to_string()]),
            ..TrainingParams::default()
        },
    };
    let error = fit_model(&request).expect_err("inconsistent names must be refused");
    assert!(error.to_string().contains("feature_names length"));
}

#[test]
fn least_squares_refuses_negative_or_nonfinite_weights() {
    let design = vec![vec![1.0, 0.0], vec![1.0, 1.0], vec![1.0, 2.0]];
    let y = vec![1.0, 3.0, 5.0];
    for invalid in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let weights = vec![invalid, 1.0, 1.0];
        let error = fit_least_squares(&design, &y, Some(&weights), true)
            .expect_err("invalid weights must be refused before numerical work");
        assert!(error.to_string().contains("finite and non-negative"));
    }
}
