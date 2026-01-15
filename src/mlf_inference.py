def get_mlf_switching_points(alignment_pairs):
    """
    Given a list of alignment pairs, this function identifies the switching points
    where the language changes in a Matrix Language Frame Model
    Valid switching points are identified where the matrix language provides the surface order for a CS utterance;
    and where all system morphemes with grammatical relations external to the head constituent are from the matrix language.
    """
    
