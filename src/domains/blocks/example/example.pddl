(define (problem blocks-example)
    (:domain blocks)
    (:objects
        d - block
        b - block
        a - block
        c - block
    )
    (:init
        (clear a)
        (clear c)
        (clear d)
        (ontable a)
        (ontable b)
        (ontable c)
        (on d b)
        (handempty)
    )
    (:goal (and (on a d)))
)
